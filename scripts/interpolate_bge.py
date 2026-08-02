#!/usr/bin/env python3
"""在原始 BGE 与蒸馏检查点之间做权重插值。"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--base", default="BAAI/bge-small-zh-v1.5")
p.add_argument("--student", type=Path, required=True)
p.add_argument("--cache-dir", type=Path, required=True)
p.add_argument("--output-root", type=Path, required=True)
p.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 0.75])
a = p.parse_args()

base = AutoModel.from_pretrained(a.base, cache_dir=a.cache_dir, local_files_only=True)
student = AutoModel.from_pretrained(a.student, local_files_only=True)
base_state, student_state = base.state_dict(), student.state_dict()
tokenizer = AutoTokenizer.from_pretrained(a.base, cache_dir=a.cache_dir, local_files_only=True)
for alpha in a.alphas:
    mixed = {}
    for key, value in base_state.items():
        target = student_state[key]
        mixed[key] = value if not torch.is_floating_point(value) else value.lerp(target.to(value.dtype), alpha)
    base.load_state_dict(mixed)
    output = a.output_root / f"alpha-{alpha:.2f}"
    base.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    (output / "interpolation.json").write_text(json.dumps({"alpha": alpha, "base": a.base, "student": str(a.student)}, indent=2), encoding="utf-8")
    print(output)
