#!/usr/bin/env python3
"""用 Qwen 4B 主教师和冻结 BGE 构建 listwise 蒸馏监督。"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

QWEN_ID = "Qwen/Qwen3-Embedding-4B"
BGE_ID = "BAAI/bge-small-zh-v1.5"
QWEN_INSTRUCTION = "Given a Chinese meme search query, retrieve meme texts that match the intended chat meaning and emotion"
FIELDS = {1: "ocr", 2: "filename", 3: "vision"}
FIELD_TEXT = {"ocr": "ocr_text_clean", "filename": "filename_text_clean", "vision": "vision_text_clean"}


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--search-dir", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--qwen-documents", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--seed", type=int, default=20260802)
    return p.parse_args()


def vector_map(path: Path) -> list[tuple[int, str]]:
    data = path.read_bytes()
    if data[:4] != b"EMAP" or struct.unpack_from("<H", data, 4)[0] != 1:
        raise ValueError("不兼容的 EMAP")
    count = struct.unpack_from("<I", data, 12)[0]
    return [(struct.unpack_from("<I", data, 16 + i * 8)[0], FIELDS[data[16 + i * 8 + 4]]) for i in range(count)]


def bge_vectors(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:4] != b"EVEC":
        raise ValueError("不兼容的 EVEC")
    dimension, count = struct.unpack_from("<II", data, 12)
    result = np.frombuffer(data, dtype="<f4", offset=20).reshape(count, dimension).copy()
    return result


def last_token(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if bool((mask[:, -1].sum() == mask.shape[0]).item()):
        return hidden[:, -1]
    lengths = mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]


@torch.inference_mode()
def encode(model_id: str, cache: Path, texts: list[str], batch_size: int, max_length: int, qwen: bool) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache, padding_side="left" if qwen else "right", local_files_only=True)
    model = AutoModel.from_pretrained(model_id, cache_dir=cache, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).eval().cuda()
    rows = []
    for start in range(0, len(texts), batch_size):
        current = texts[start:start + batch_size]
        if qwen:
            current = [f"Instruct: {QWEN_INSTRUCTION}\nQuery:{text}" for text in current]
        batch = tokenizer(current, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")
        hidden = model(**batch).last_hidden_state
        pooled = last_token(hidden, batch["attention_mask"]) if qwen else hidden[:, 0]
        rows.append(F.normalize(pooled.float(), p=2, dim=1).cpu().numpy())
        if start % (batch_size * 20) == 0:
            print(f"  {model_id}: {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    del model, tokenizer
    torch.cuda.empty_cache()
    return np.concatenate(rows)


def topk_matrix(queries: np.ndarray, documents: np.ndarray, k: int, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    docs = torch.from_numpy(documents).to("cuda", dtype=torch.float16)
    all_scores, all_ids = [], []
    for start in range(0, len(queries), batch_size):
        query = torch.from_numpy(queries[start:start + batch_size]).to("cuda", dtype=torch.float16)
        values, ids = torch.topk(query @ docs.T, k=k, dim=1)
        all_scores.append(values.float().cpu().numpy())
        all_ids.append(ids.cpu().numpy())
    del docs
    torch.cuda.empty_cache()
    return np.concatenate(all_scores), np.concatenate(all_ids)


def main() -> None:
    a = arguments()
    started = time.perf_counter()
    images = json.loads((a.search_dir / "index.json").read_text(encoding="utf-8"))
    plan = json.loads(a.queries.read_text(encoding="utf-8"))
    rows = plan["queries"]
    mapping = vector_map(a.search_dir / "vector-map.bin")
    documents = [images[image_index][FIELD_TEXT[field]] for image_index, field in mapping]
    if any(not text for text in documents):
        raise ValueError("vector-map 指向空文本")
    qwen_docs = np.load(a.qwen_documents).astype(np.float32)
    base_docs = bge_vectors(a.search_dir / "vectors.bin")
    if qwen_docs.shape[0] != len(mapping) or base_docs.shape[0] != len(mapping):
        raise ValueError("教师文档向量与当前 vector-map 数量不一致")
    query_texts = [row["query"] for row in rows]
    print("编码 Qwen 查询", flush=True)
    qwen_queries = encode(QWEN_ID, a.cache_dir, query_texts, a.batch_size, a.max_length, True)
    print("编码冻结 BGE 查询", flush=True)
    base_queries = encode(BGE_ID, a.cache_dir, query_texts, a.batch_size * 2, a.max_length, False)
    print("精确候选召回", flush=True)
    q_scores, q_ids = topk_matrix(qwen_queries, qwen_docs, 40)
    b_scores, b_ids = topk_matrix(base_queries, base_docs, 40)
    vectors_by_image: dict[str, list[int]] = defaultdict(list)
    for vector_id, (image_index, _) in enumerate(mapping):
        vectors_by_image[images[image_index]["id"]].append(vector_id)

    n, k = len(rows), a.candidates
    candidate_ids = np.full((n, k), -1, dtype=np.int32)
    teacher_scores = np.full((n, k), -10, dtype=np.float32)
    base_scores = np.full((n, k), -10, dtype=np.float32)
    grades = np.zeros((n, k), dtype=np.float32)
    split = np.zeros(n, dtype=np.uint8)
    bucket_names = ["general", "positive", "negative", "contrast"]
    bucket_to_id = {name: i for i, name in enumerate(bucket_names)}
    buckets = np.array([bucket_to_id[row["bucket"]] for row in rows], dtype=np.uint8)
    candidate_texts = np.empty((n, k), dtype=object)
    metadata_rows = []

    for index, row in enumerate(rows):
        # 同一 query 的所有图片改写固定落在同一内部 split。
        split[index] = 1 if int(hashlib.sha256(row["query"].lower().encode()).hexdigest(), 16) % 10 == 0 else 0
        known = vectors_by_image.get(row["known_positive_image_id"], [])
        known_text = row.get("known_positive_text", "")
        exact_known = [vector_id for vector_id in known if documents[vector_id] == known_text]
        if exact_known: known = exact_known
        conflict_override = False
        if known:
            positive = max(known, key=lambda vector_id: float(qwen_queries[index] @ qwen_docs[vector_id]))
            positive_grade = 3.0
            teacher_best = int(q_ids[index, 0])
            known_score = float(qwen_queries[index] @ qwen_docs[positive])
            teacher_best_score = float(qwen_queries[index] @ qwen_docs[teacher_best])
            if False and row["bucket"] == "positive" and teacher_best_score - known_score > 0.08:
                positive, positive_grade, conflict_override = teacher_best, 2.0, True
        else:
            positive = int(q_ids[index, 0])
            positive_grade = 2.0
        selected = [positive]
        positive_image = mapping[positive][0]

        def add_candidates(source: np.ndarray) -> None:
            for value in source:
                vector_id = int(value)
                image_index = mapping[vector_id][0]
                if vector_id in selected or image_index == positive_image:
                    continue
                if documents[vector_id] in {documents[item] for item in selected}:
                    continue
                selected.append(vector_id)
                if len(selected) >= k:
                    return

        # 教师近邻、原始学生近邻交错，兼顾语义困难负例和学生当前误召回。
        for offset in range(1, 40):
            add_candidates(q_ids[index, offset:offset + 1])
            if len(selected) >= k:
                break
            add_candidates(b_ids[index, offset:offset + 1])
            if len(selected) >= k:
                break
        if len(selected) < k:
            raise RuntimeError(f"候选不足：{row['id']}")
        candidate_ids[index] = selected
        teacher_scores[index] = qwen_docs[selected] @ qwen_queries[index]
        base_scores[index] = base_docs[selected] @ base_queries[index]
        grades[index, 0] = positive_grade
        # 教师选择的次近邻作为弱相关 1 级，其余为困难负例 0 级。
        if k > 1 and (row["positive_confidence"] == "teacher" or row["bucket"] == "positive"):
            grades[index, 1] = 1.0
        candidate_texts[index] = [documents[value] for value in selected]
        metadata_rows.append({
            **row, "internal_split": "validation" if split[index] else "train", "teacher_conflict_override": conflict_override,
            "candidate_vector_ids": selected,
            "candidate_image_ids": [images[mapping[value][0]]["id"] for value in selected],
            "candidate_fields": [mapping[value][1] for value in selected],
        })

    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.output, queries=np.asarray(query_texts, dtype=object), candidate_texts=candidate_texts,
        candidate_ids=candidate_ids, teacher_scores=teacher_scores.astype(np.float16),
        base_scores=base_scores.astype(np.float16), grades=grades.astype(np.float16),
        buckets=buckets, split=split, base_query_embeddings=base_queries.astype(np.float16),
        base_candidate_embeddings=base_docs[candidate_ids].astype(np.float16),
    )
    fingerprint = hashlib.sha256(a.output.read_bytes()).hexdigest()
    metadata = {
        "schema_version": 1, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "qwen_model": QWEN_ID, "qwen_instruction": QWEN_INSTRUCTION,
        "base_model": BGE_ID, "query_fingerprint": plan["query_fingerprint"],
        "supervision_sha256": fingerprint, "rows": n, "candidates_per_query": k,
        "bucket_counts": Counter(row["bucket"] for row in rows),
        "split_counts": Counter("validation" if value else "train" for value in split),
        "known_positive_rows": sum(bool(row["known_positive_image_id"]) for row in rows),
        "teacher_conflict_overrides": sum(bool(row["teacher_conflict_override"]) for row in metadata_rows),
        "elapsed_seconds": round(time.perf_counter() - started, 2), "samples": metadata_rows,
    }
    a.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in metadata.items() if key != "samples"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
