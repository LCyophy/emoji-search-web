#!/usr/bin/env python3
"""使用冻结文档向量比较原始 BGE 与蒸馏学生的新增聊天场景查询能力。"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

BASE_ID = "BAAI/bge-small-zh-v1.5"
FIELDS = {1: "ocr", 2: "filename", 3: "vision"}
FIELD_WEIGHTS = {"ocr": 1.0, "filename": 0.95, "vision": 0.85}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-dir", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--base-documents", type=Path, required=True)
    parser.add_argument("--student-documents", type=Path, required=True)
    parser.add_argument("--training-queries", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--top-k-vectors", type=int, default=200)
    return parser.parse_args()


def load_vector_map(path: Path) -> list[tuple[int, str]]:
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 12)[0]
    return [(struct.unpack_from("<I", data, 16 + index * 8)[0], FIELDS[data[16 + index * 8 + 4]]) for index in range(count)]


@torch.inference_mode()
def encode_queries(model_path: str | Path, cache_dir: Path, texts: list[str], batch_size: int, max_length: int) -> tuple[np.ndarray, float]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=cache_dir, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_path, cache_dir=cache_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().cuda()
    started = time.perf_counter()
    rows = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start:start + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to("cuda")
        rows.append(F.normalize(model(**batch).last_hidden_state[:, 0].float(), p=2, dim=1).cpu().numpy())
    elapsed = time.perf_counter() - started
    del model, tokenizer
    torch.cuda.empty_cache()
    return np.concatenate(rows), elapsed


def retrieve(
    queries: np.ndarray,
    documents: np.ndarray,
    mapping: list[tuple[int, str]],
    images: list[dict],
    top_k_vectors: int,
) -> tuple[list[list[dict]], float]:
    started = time.perf_counter()
    document_tensor = torch.from_numpy(documents).to("cuda", dtype=torch.float16)
    query_tensor = torch.from_numpy(queries).to("cuda", dtype=torch.float16)
    scores, vector_ids = torch.topk(query_tensor @ document_tensor.T, k=top_k_vectors, dim=1)
    output = []
    for score_row, vector_row in zip(scores.float().cpu().numpy(), vector_ids.cpu().numpy(), strict=True):
        best: dict[int, tuple[float, str]] = {}
        for score, vector_id in zip(score_row, vector_row, strict=True):
            image_index, field = mapping[int(vector_id)]
            weighted = max(0.0, float(score)) * FIELD_WEIGHTS[field]
            if image_index not in best or weighted > best[image_index][0]:
                best[image_index] = (weighted, field)
        ranked = sorted(best.items(), key=lambda item: item[1][0], reverse=True)[:20]
        output.append([
            {
                "rank": rank,
                "image_id": images[image_index]["id"],
                "collection": images[image_index].get("collection", ""),
                "score": round(score, 6),
                "field": field,
                "ocr": images[image_index].get("ocr_text_clean", ""),
                "filename": images[image_index].get("filename_text_clean", ""),
                "vision": images[image_index].get("vision_text_clean", ""),
                "image_url": images[image_index].get("image_url", ""),
            }
            for rank, (image_index, (score, field)) in enumerate(ranked, 1)
        ])
    elapsed = time.perf_counter() - started
    del document_tensor, query_tensor
    torch.cuda.empty_cache()
    return output, elapsed


def relevant_rank(item: dict, hits: list[dict]) -> int | None:
    include = re.compile(item["relevant_pattern"])
    exclude = re.compile(item["exclude_pattern"]) if item.get("exclude_pattern") else None
    for hit in hits:
        text = " ".join((hit["ocr"], hit["filename"], hit["vision"]))
        if include.search(text) and not (exclude and exclude.search(text)):
            return hit["rank"]
    return None


def metrics(ranks: list[int | None]) -> dict[str, float | int]:
    return {
        "queries": len(ranks),
        "mrr@10": float(np.mean([1 / rank if rank and rank <= 10 else 0 for rank in ranks])),
        "ndcg@10": float(np.mean([1 / math.log2(rank + 1) if rank and rank <= 10 else 0 for rank in ranks])),
        "hit@5": float(np.mean([bool(rank and rank <= 5) for rank in ranks])),
        "recall@20": float(np.mean([rank is not None for rank in ranks])),
    }


def main() -> None:
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA")
    items = json.loads(args.queries.read_text(encoding="utf-8-sig"))["items"]
    images = json.loads((args.search_dir / "index.json").read_text(encoding="utf-8"))
    mapping = load_vector_map(args.search_dir / "vector-map.bin")
    if len(mapping) != np.load(args.base_documents, mmap_mode="r").shape[0]:
        raise ValueError("文档向量与 vector-map 数量不一致")
    training_queries: set[str] = set()
    if args.training_queries:
        payload = json.loads(args.training_queries.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("queries", payload.get("items", []))
        training_queries = {row["query"] for row in rows}
    exact_overlap = sorted(item["query"] for item in items if item["query"] in training_queries)
    query_texts = [item["query"] for item in items]
    systems = {}
    for name, model_path, document_path in (
        ("base_bge", BASE_ID, args.base_documents),
        ("distilled_bge", args.student, args.student_documents),
    ):
        vectors, embedding_seconds = encode_queries(model_path, args.cache_dir, query_texts, args.batch_size, args.max_length)
        hits, search_seconds = retrieve(
            vectors, np.load(document_path).astype(np.float32), mapping, images, args.top_k_vectors
        )
        systems[name] = {"hits": hits, "embedding_seconds": embedding_seconds, "search_seconds": search_seconds}
    report_rows = []
    grouped: dict[str, dict[str, list[int | None]]] = defaultdict(lambda: defaultdict(list))
    for index, item in enumerate(items):
        system_rows = {}
        for name, system in systems.items():
            hits = system["hits"][index]
            rank = relevant_rank(item, hits)
            grouped[name]["overall"].append(rank)
            grouped[name][f"level:{item['level']}"] .append(rank)
            grouped[name][f"scenario:{item['scenario']}"] .append(rank)
            system_rows[name] = {"relevant_rank": rank, "top5": hits[:5]}
        base_rank = system_rows["base_bge"]["relevant_rank"] or 999
        student_rank = system_rows["distilled_bge"]["relevant_rank"] or 999
        report_rows.append({
            **item,
            "exact_training_overlap": item["query"] in training_queries,
            "outcome": "improved" if student_rank < base_rank else "regressed" if student_rank > base_rank else "tied",
            "systems": system_rows,
        })
    summary = {}
    for name, groups in grouped.items():
        summary[name] = {group: metrics(ranks) for group, ranks in groups.items()}
        summary[name]["speed"] = {
            "query_embedding_ms_per_query_batched": systems[name]["embedding_seconds"] * 1000 / len(items),
            "gpu_exact_search_ms_per_query": systems[name]["search_seconds"] * 1000 / len(items),
        }
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "image_count": len(images),
        "vector_count": len(mapping),
        "query_count": len(items),
        "exact_training_overlap_count": len(exact_overlap),
        "exact_training_overlaps": exact_overlap,
        "summary": summary,
        "outcomes": {
            "improved": sum(row["outcome"] == "improved" for row in report_rows),
            "tied": sum(row["outcome"] == "tied" for row in report_rows),
            "regressed": sum(row["outcome"] == "regressed" for row in report_rows),
        },
        "queries": report_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "summary": summary,
        "outcomes": report["outcomes"],
        "exact_training_overlaps": exact_overlap,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

