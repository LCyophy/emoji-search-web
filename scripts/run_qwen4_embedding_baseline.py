#!/usr/bin/env python3
"""使用 Qwen3-Embedding-4B 复现 ChineseBQB GPU 精确检索基线。"""

import json
import os
import time

import torch

import gpu_embedding_baseline as base

MODEL_ID = "Qwen/Qwen3-Embedding-4B"


def main() -> None:
    args = base.arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(args.cache_dir.resolve()))
    images = json.loads((args.search_dir / "index.json").read_text(encoding="utf-8"))
    mapping = base.vector_map(args.search_dir / "vector-map.bin")
    texts = []
    for image_index, field in mapping:
        image = images[image_index]
        text = image.get(base.FIELD_KEYS[field], "")
        texts.append(text)
    if any(not text for text in texts):
        raise ValueError("vector-map 指向空字段")
    query_rows = base.queries(args.queries)
    print(f"加载 {MODEL_ID} / {torch.cuda.get_device_name(0)}", flush=True)
    encoder = base.Encoder(MODEL_ID, args.cache_dir, args.max_length, base.QWEN_INSTRUCTION)
    result = base.evaluate("qwen", encoder, texts, mapping, images, query_rows, args)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu": torch.cuda.get_device_name(0), "image_count": len(images),
        "vector_count": len(mapping), "max_length": args.max_length,
        "qwen_instruction": base.QWEN_INSTRUCTION, "reports": [result],
    }
    output = args.output_dir / "retrieval-results.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{output}")


if __name__ == "__main__":
    main()
