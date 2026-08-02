#!/usr/bin/env python3
"""复现构建端字段映射并运行 GPU embedding 基线。"""

import json
import os
import time

import torch

import gpu_embedding_baseline as base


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
        if field == "filename":
            text = " ".join(filter(None, (
                image.get("filename_text_clean", ""), image.get("category_text_clean", "")
            )))
        else:
            text = image.get(base.FIELD_KEYS[field], "")
        texts.append(text)
    if any(not text for text in texts):
        raise ValueError("vector-map 指向空字段")
    query_rows = base.queries(args.queries)
    selected = ("qwen", "bge") if args.models == "both" else (args.models,)
    configs = {
        "qwen": ("Qwen/Qwen3-Embedding-4B", base.QWEN_INSTRUCTION),
        "bge": ("BAAI/bge-small-zh-v1.5", None),
    }
    reports = []
    for name in selected:
        model_id, instruction = configs[name]
        print(f"加载 {model_id} / {torch.cuda.get_device_name(0)}", flush=True)
        encoder = base.Encoder(model_id, args.cache_dir, args.max_length, instruction)
        reports.append(base.evaluate(name, encoder, texts, mapping, images, query_rows, args))
        del encoder
        torch.cuda.empty_cache()
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu": torch.cuda.get_device_name(0), "image_count": len(images),
        "vector_count": len(mapping), "max_length": args.max_length,
        "qwen_instruction": base.QWEN_INSTRUCTION, "reports": reports,
    }
    output = args.output_dir / "retrieval-results.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{output}")


if __name__ == "__main__":
    main()

