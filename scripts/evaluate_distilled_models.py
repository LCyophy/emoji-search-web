#!/usr/bin/env python3
"""比较原始 BGE、蒸馏学生与 Qwen 4B 教师的质量和 GPU 速度。"""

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
QWEN_ID = "Qwen/Qwen3-Embedding-4B"
QWEN_INSTRUCTION = "Given a Chinese meme search query, retrieve meme texts that match the intended chat meaning and emotion"
FIELDS = {1: "ocr", 2: "filename", 3: "vision"}
FIELD_TEXT = {"ocr": "ocr_text_clean", "filename": "filename_text_clean", "vision": "vision_text_clean"}
FIELD_WEIGHTS = {"ocr": 1.0, "filename": 0.95, "vision": 0.85}


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--search-dir", type=Path, required=True)
    p.add_argument("--student", type=Path, required=True)
    p.add_argument("--qwen-documents", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--workplace", type=Path, required=True)
    p.add_argument("--positive-workplace", type=Path, required=True)
    p.add_argument("--general-replay", type=Path, required=True)
    p.add_argument("--rubric", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--top-k-vectors", type=int, default=200)
    return p.parse_args()


def vector_map(path: Path) -> list[tuple[int, str]]:
    data = path.read_bytes(); count = struct.unpack_from("<I", data, 12)[0]
    return [(struct.unpack_from("<I", data, 16 + i * 8)[0], FIELDS[data[16 + i * 8 + 4]]) for i in range(count)]


def last_token(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if bool((mask[:, -1].sum() == mask.shape[0]).item()): return hidden[:, -1]
    lengths = mask.sum(1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]


@torch.inference_mode()
def encode_model(model_path: str | Path, cache: Path, texts: list[str], batch_size: int, max_length: int, qwen: bool = False) -> tuple[np.ndarray, float]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=cache, local_files_only=True, padding_side="left" if qwen else "right")
    model = AutoModel.from_pretrained(model_path, cache_dir=cache, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
    started = time.perf_counter(); rows = []
    for start in range(0, len(texts), batch_size):
        current = texts[start:start + batch_size]
        if qwen: current = [f"Instruct: {QWEN_INSTRUCTION}\nQuery:{text}" for text in current]
        batch = tokenizer(current, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")
        hidden = model(**batch).last_hidden_state
        pooled = last_token(hidden, batch["attention_mask"]) if qwen else hidden[:, 0]
        rows.append(F.normalize(pooled.float(), p=2, dim=1).cpu().numpy())
    elapsed = time.perf_counter() - started
    del model, tokenizer; torch.cuda.empty_cache()
    return np.concatenate(rows), elapsed


def query_rows(workplace: Path, positive: Path, general: Path) -> tuple[list[dict], list[dict]]:
    work = []
    for path, suite in ((workplace, "negative"), (positive, "positive")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for split, rows in payload["splits"].items():
            work.extend(dict(row, split=split, suite=suite) for row in rows)
    replay = json.loads(general.read_text(encoding="utf-8"))["queries"]
    return work, replay


def retrieve(query_vectors: np.ndarray, doc_vectors: np.ndarray, mapping: list[tuple[int, str]], images: list[dict], top_vectors: int) -> tuple[list[list[dict]], float]:
    started = time.perf_counter(); output = []
    docs = torch.from_numpy(doc_vectors).to("cuda", dtype=torch.float16)
    for start in range(0, len(query_vectors), 128):
        query = torch.from_numpy(query_vectors[start:start + 128]).to("cuda", dtype=torch.float16)
        values, ids = torch.topk(query @ docs.T, k=top_vectors, dim=1)
        for score_row, id_row in zip(values.float().cpu().numpy(), ids.cpu().numpy(), strict=True):
            best: dict[int, tuple[float, str, int]] = {}
            for score, vector_id in zip(score_row, id_row, strict=True):
                image_index, field = mapping[int(vector_id)]
                weighted = max(0.0, float(score)) * FIELD_WEIGHTS[field]
                if image_index not in best or weighted > best[image_index][0]: best[image_index] = (weighted, field, int(vector_id))
            ranked = sorted(best.items(), key=lambda item: item[1][0], reverse=True)[:20]
            output.append([{
                "rank": rank, "image_id": images[image_index]["id"], "collection": images[image_index]["collection"],
                "score": round(score, 6), "field": field,
                "ocr": images[image_index].get("ocr_text_clean", ""), "filename": images[image_index].get("filename_text_clean", ""),
                "vision": images[image_index].get("vision_text_clean", ""), "image_url": images[image_index].get("image_url", ""),
            } for rank, (image_index, (score, field, _)) in enumerate(ranked, 1)])
    elapsed = time.perf_counter() - started
    del docs; torch.cuda.empty_cache()
    return output, elapsed


def binary_metrics(ranks: list[int | None], limit: int = 10) -> dict[str, float]:
    return {
        f"mrr@{limit}": float(np.mean([1 / rank if rank and rank <= limit else 0 for rank in ranks])),
        "hit@5": float(np.mean([bool(rank and rank <= 5) for rank in ranks])),
        "recall@20": float(np.mean([bool(rank and rank <= 20) for rank in ranks])),
        f"ndcg@{limit}": float(np.mean([1 / math.log2(rank + 1) if rank and rank <= limit else 0 for rank in ranks])),
    }


def text(hit: dict) -> str: return " ".join((hit["ocr"], hit["filename"], hit["vision"]))


def main() -> None:
    a = arguments(); a.output_dir.mkdir(parents=True, exist_ok=True)
    images = json.loads((a.search_dir / "index.json").read_text(encoding="utf-8")); mapping = vector_map(a.search_dir / "vector-map.bin")
    documents = [images[image_index][FIELD_TEXT[field]] for image_index, field in mapping]
    workplace, replay = query_rows(a.workplace, a.positive_workplace, a.general_replay)
    all_queries = workplace + replay; query_texts = [row["query"] for row in all_queries]
    systems = {}
    for name, path in (("base_bge", BASE_ID), ("distilled_bge", a.student)):
        print(f"编码 {name} 文档", flush=True)
        docs, document_seconds = encode_model(path, a.cache_dir, documents, a.batch_size, a.max_length)
        np.save(a.output_dir / f"{name}-documents-f16.npy", docs.astype(np.float16))
        queries, query_seconds = encode_model(path, a.cache_dir, query_texts, a.batch_size, a.max_length)
        results, search_seconds = retrieve(queries, docs, mapping, images, a.top_k_vectors)
        systems[name] = {"results": results, "document_seconds": document_seconds, "query_seconds": query_seconds, "search_seconds": search_seconds, "dimension": docs.shape[1]}
    print("编码 Qwen 4B 查询", flush=True)
    qwen_queries, qwen_query_seconds = encode_model(QWEN_ID, a.cache_dir, query_texts, max(16, a.batch_size // 4), a.max_length, True)
    qwen_docs = np.load(a.qwen_documents).astype(np.float32)
    qwen_results, qwen_search_seconds = retrieve(qwen_queries, qwen_docs, mapping, images, a.top_k_vectors)
    systems["qwen4_teacher"] = {"results": qwen_results, "document_seconds": 0.0, "query_seconds": qwen_query_seconds, "search_seconds": qwen_search_seconds, "dimension": qwen_docs.shape[1]}
    rubric = {row["id"]: row for row in json.loads(a.rubric.read_text(encoding="utf-8"))["items"]}
    report_systems = {}
    for name, system in systems.items():
        results = system["results"]
        workplace_results, replay_results = results[:len(workplace)], results[len(workplace):]
        replay_ranks = []
        for row, hits in zip(replay, replay_results, strict=True):
            relevant = set(row["relevant_image_ids"]); replay_ranks.append(next((hit["rank"] for hit in hits if hit["image_id"] in relevant), None))
        intent_ranks, negative_ranks, positive_ranks = [], [], []
        for row, hits in zip(workplace, workplace_results, strict=True):
            if row["id"] not in rubric: continue
            rule = rubric[row["id"]]; include = re.compile(rule["relevant_pattern"]); exclude = re.compile(rule["exclude_pattern"]) if rule["exclude_pattern"] else None
            rank = next((hit["rank"] for hit in hits if include.search(text(hit)) and not (exclude and exclude.search(text(hit)))), None)
            intent_ranks.append(rank); (positive_ranks if row["suite"] == "positive" else negative_ranks).append(rank)
        teacher_hits = systems["qwen4_teacher"]["results"][:len(workplace)]
        overlap = []
        for hits, teacher in zip(workplace_results, teacher_hits, strict=True):
            overlap.append(len({x["image_id"] for x in hits[:10]} & {x["image_id"] for x in teacher[:10]}) / 10)
        report_systems[name] = {
            "dimension": system["dimension"], "general_replay": binary_metrics(replay_ranks),
            "workplace_test_intent": binary_metrics(intent_ranks), "negative_test_intent": binary_metrics(negative_ranks),
            "positive_test_intent": binary_metrics(positive_ranks), "qwen_top10_overlap": float(np.mean(overlap)),
            "speed": {
                "document_vectors_per_second": len(documents) / max(system["document_seconds"], 1e-9),
                "query_embedding_ms": system["query_seconds"] * 1000 / len(all_queries),
                "gpu_exact_search_ms": system["search_seconds"] * 1000 / len(all_queries),
            },
        }
    serialized = []
    for index, row in enumerate(all_queries):
        serialized.append({**row, "systems": {name: system["results"][index] for name, system in systems.items()}})
    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "image_count": len(images), "vector_count": len(mapping), "query_count": len(all_queries), "systems": report_systems, "queries": serialized}
    (a.output_dir / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"systems": report_systems}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
