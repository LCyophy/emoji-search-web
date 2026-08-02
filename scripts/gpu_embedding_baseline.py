#!/usr/bin/env python3
"""在 ChineseBQB 多字段文本上比较 BGE 与 Qwen3-Embedding 精确语义检索。"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

FIELDS = {1: "ocr", 2: "filename", 3: "vision"}
FIELD_KEYS = {"ocr": "ocr_text_clean", "filename": "filename_text_clean", "vision": "vision_text_clean"}
FIELD_WEIGHTS = {"ocr": 1.0, "filename": 0.95, "vision": 0.85}
QWEN_INSTRUCTION = "Given a Chinese meme search query, retrieve meme texts that match the intended chat meaning and emotion"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-dir", type=Path, default=Path("artifacts/chinesebqb/search"))
    parser.add_argument("--queries", type=Path, default=Path("evaluation/workplace-queries.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qwen-baseline"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/model-cache"))
    parser.add_argument("--models", choices=("both", "qwen", "bge"), default="both")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def vector_map(path: Path) -> list[tuple[int, str]]:
    data = path.read_bytes()
    if data[:4] != b"EMAP" or struct.unpack_from("<H", data, 4)[0] != 1:
        raise ValueError("不兼容的 EMAP 文件")
    count = struct.unpack_from("<I", data, 12)[0]
    rows = []
    for index in range(count):
        offset = 16 + index * 8
        field = FIELDS.get(data[offset + 4])
        if field is None:
            raise ValueError("未知向量字段")
        rows.append((struct.unpack_from("<I", data, offset)[0], field))
    return rows


def queries(path: Path) -> list[dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [dict(item, split=split) for split, items in payload["splits"].items() for item in items]


def last_token(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if bool((mask[:, -1].sum() == mask.shape[0]).item()):
        return hidden[:, -1]
    lengths = mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]


class Encoder:
    def __init__(self, model_id: str, cache_dir: Path, max_length: int, instruction: str | None):
        self.model_id = model_id
        self.max_length = max_length
        self.instruction = instruction
        qwen = "Qwen" in model_id
        self.qwen = qwen
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, cache_dir=cache_dir, padding_side="left" if qwen else "right"
        )
        self.model = AutoModel.from_pretrained(
            model_id, cache_dir=cache_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval().cuda()

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int, is_query: bool = False) -> np.ndarray:
        if is_query and self.instruction:
            texts = [f"Instruct: {self.instruction}\nQuery:{text}" for text in texts]
        output: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start:start + batch_size], padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt"
            ).to("cuda")
            hidden = self.model(**batch).last_hidden_state
            pooled = last_token(hidden, batch["attention_mask"]) if self.qwen else hidden[:, 0]
            output.append(F.normalize(pooled.float(), p=2, dim=1).cpu().numpy())
            if start % (batch_size * 20) == 0:
                print(f"  encoded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
        return np.concatenate(output)


def top_images(scores: np.ndarray, mapping: list[tuple[int, str]], images: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    vector_limit = min(len(scores), max(200, limit * 20))
    vector_ids = np.argpartition(scores, -vector_limit)[-vector_limit:]
    best: dict[int, tuple[float, str]] = {}
    for vector_id in vector_ids:
        image_index, field = mapping[int(vector_id)]
        weighted = max(0.0, float(scores[vector_id])) * FIELD_WEIGHTS[field]
        if image_index not in best or weighted > best[image_index][0]:
            best[image_index] = (weighted, field)
    ranked = sorted(best.items(), key=lambda item: item[1][0], reverse=True)[:limit]
    result = []
    for rank, (image_index, (score, field)) in enumerate(ranked, 1):
        image = images[image_index]
        result.append({
            "rank": rank, "image_index": image_index, "id": image["id"],
            "score": round(score, 6), "field": field,
            "ocr": image.get("ocr_text_clean", ""),
            "filename": image.get("filename_text_clean", ""),
            "vision": image.get("vision_text_clean", ""),
            "output_path": image.get("output_path", ""),
        })
    return result


def evaluate(name: str, encoder: Encoder, texts: list[str], mapping: list[tuple[int, str]],
             images: list[dict[str, Any]], query_rows: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    vector_path = args.output_dir / f"{name}-documents-f16.npy"
    started = time.perf_counter()
    if vector_path.exists() and not args.force:
        document_vectors = np.load(vector_path).astype(np.float32)
        build_seconds = 0.0
        print(f"复用 {vector_path}")
    else:
        document_vectors = encoder.encode(texts, args.batch_size)
        np.save(vector_path, document_vectors.astype(np.float16))
        build_seconds = time.perf_counter() - started
    query_started = time.perf_counter()
    query_vectors = encoder.encode([row["query"] for row in query_rows], args.batch_size, True)
    query_ms = (time.perf_counter() - query_started) * 1000 / len(query_rows)
    dimensions = [document_vectors.shape[1]] + ([512] if name == "qwen" else [])
    variants = []
    for dimension in dimensions:
        docs = document_vectors[:, :dimension].copy()
        docs /= np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
        qvecs = query_vectors[:, :dimension].copy()
        qvecs /= np.maximum(np.linalg.norm(qvecs, axis=1, keepdims=True), 1e-12)
        search_started = time.perf_counter()
        matrix = qvecs @ docs.T
        search_ms = (time.perf_counter() - search_started) * 1000 / len(query_rows)
        rows = []
        for query, score_row in zip(query_rows, matrix, strict=True):
            rows.append({**query, "results": top_images(score_row, mapping, images, args.top_k)})
        variants.append({"dimension": dimension, "search_ms_per_query": search_ms, "queries": rows})
    return {
        "model": encoder.model_id, "document_count": len(texts), "build_seconds": build_seconds,
        "query_ms_per_query": query_ms, "variants": variants,
    }


def main() -> None:
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(args.cache_dir.resolve()))
    images = json.loads((args.search_dir / "index.json").read_text(encoding="utf-8"))
    mapping = vector_map(args.search_dir / "vector-map.bin")
    texts = [images[image_index][FIELD_KEYS[field]] for image_index, field in mapping]
    if any(not text for text in texts):
        raise ValueError("vector-map 指向空字段")
    query_rows = queries(args.queries)
    selected = ("qwen", "bge") if args.models == "both" else (args.models,)
    configs = {
        "qwen": ("Qwen/Qwen3-Embedding-4B", QWEN_INSTRUCTION),
        "bge": ("BAAI/bge-small-zh-v1.5", None),
    }
    reports = []
    for name in selected:
        model_id, instruction = configs[name]
        print(f"加载 {model_id} / {torch.cuda.get_device_name(0)}", flush=True)
        encoder = Encoder(model_id, args.cache_dir, args.max_length, instruction)
        reports.append(evaluate(name, encoder, texts, mapping, images, query_rows, args))
        del encoder
        torch.cuda.empty_cache()
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu": torch.cuda.get_device_name(0), "image_count": len(images), "vector_count": len(mapping),
        "max_length": args.max_length, "qwen_instruction": QWEN_INSTRUCTION, "reports": reports,
    }
    output = args.output_dir / "retrieval-results.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{output}")


if __name__ == "__main__":
    main()

