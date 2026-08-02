#!/usr/bin/env python3
"""在同一套聊天盲测上评估 Qwen3-Embedding-4B 教师。"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from evaluate_chat_selftest import load_vector_map, metrics, relevant_rank, retrieve

QWEN_ID = "Qwen/Qwen3-Embedding-4B"
QWEN_INSTRUCTION = "Given a Chinese meme search query, retrieve meme texts that match the intended chat meaning and emotion"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-dir", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--qwen-documents", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--student-comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args()


@torch.inference_mode()
def encode_qwen(cache_dir: Path, texts: list[str], batch_size: int, max_length: int) -> tuple[np.ndarray, float]:
    tokenizer = AutoTokenizer.from_pretrained(
        QWEN_ID, cache_dir=cache_dir, local_files_only=True, padding_side="left"
    )
    model = AutoModel.from_pretrained(
        QWEN_ID, cache_dir=cache_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().cuda()
    started = time.perf_counter()
    rows = []
    for start in range(0, len(texts), batch_size):
        current = [f"Instruct: {QWEN_INSTRUCTION}\nQuery:{text}" for text in texts[start:start + batch_size]]
        batch = tokenizer(current, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")
        hidden = model(**batch).last_hidden_state
        lengths = batch["attention_mask"].sum(1) - 1
        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
        rows.append(F.normalize(pooled.float(), p=2, dim=1).cpu().numpy())
    elapsed = time.perf_counter() - started
    del model, tokenizer
    torch.cuda.empty_cache()
    return np.concatenate(rows), elapsed


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA")
    items = json.loads(args.queries.read_text(encoding="utf-8-sig"))["items"]
    images = json.loads((args.search_dir / "index.json").read_text(encoding="utf-8"))
    mapping = load_vector_map(args.search_dir / "vector-map.bin")
    query_texts = [item["query"] for item in items]
    queries, embedding_seconds = encode_qwen(args.cache_dir, query_texts, args.batch_size, args.max_length)
    hits, search_seconds = retrieve(
        queries, np.load(args.qwen_documents).astype(np.float32), mapping, images, 200
    )
    ranks = [relevant_rank(item, hits[index]) for index, item in enumerate(items)]
    grouped: dict[str, list[int | None]] = {"overall": ranks}
    for level in ("word", "phrase", "sentence"):
        grouped[f"level:{level}"] = [rank for item, rank in zip(items, ranks, strict=True) if item["level"] == level]
    summary = {name: metrics(values) for name, values in grouped.items()}
    summary["speed"] = {
        "query_embedding_ms_per_query_batched": embedding_seconds * 1000 / len(items),
        "gpu_exact_search_ms_per_query": search_seconds * 1000 / len(items),
    }
    previous = json.loads(args.student_comparison.read_text(encoding="utf-8"))
    rows = []
    for index, item in enumerate(items):
        old = previous["queries"][index]
        student_rank = old["systems"]["distilled_bge"]["relevant_rank"] or 999
        qwen_rank = ranks[index] or 999
        rows.append({
            "id": item["id"], "query": item["query"], "level": item["level"], "scenario": item["scenario"],
            "student_rank": old["systems"]["distilled_bge"]["relevant_rank"], "qwen_rank": ranks[index],
            "outcome": "qwen_better" if qwen_rank < student_rank else "student_better" if qwen_rank > student_rank else "tied",
            "qwen_top5": hits[index][:5],
        })
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": QWEN_ID,
        "instruction": QWEN_INSTRUCTION,
        "query_count": len(items),
        "vector_count": len(mapping),
        "summary": summary,
        "student_vs_qwen": {
            "qwen_better": sum(row["outcome"] == "qwen_better" for row in rows),
            "student_better": sum(row["outcome"] == "student_better" for row in rows),
            "tied": sum(row["outcome"] == "tied" for row in rows),
        },
        "queries": rows,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "student_vs_qwen": report["student_vs_qwen"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
