#!/usr/bin/env python3
"""按参数线性插值两个 BGE 检查点，用于安全的蒸馏回退评测。"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    args = parser.parse_args()
    base = AutoModel.from_pretrained(args.base, local_files_only=True)
    candidate = AutoModel.from_pretrained(args.candidate, local_files_only=True)
    with torch.no_grad():
        for target, source in zip(base.parameters(), candidate.parameters(), strict=True):
            target.copy_((1.0 - args.alpha) * target + args.alpha * source)
    args.output.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(args.output, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base, local_files_only=True).save_pretrained(args.output)
    print(f"saved {args.output} alpha={args.alpha}")


if __name__ == "__main__":
    main()
