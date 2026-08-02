#!/usr/bin/env python3
"""使用已缓存的本地Qwen 4B快照构建监督，禁止训练流程触发联网。"""

from __future__ import annotations

from pathlib import Path

import build_distillation_supervision as implementation


def local_qwen_snapshot() -> Path:
    snapshots = Path("artifacts/model-cache/models--Qwen--Qwen3-Embedding-4B/snapshots")
    rows = sorted(path for path in snapshots.iterdir() if path.is_dir())
    if len(rows) != 1:
        raise RuntimeError(f"预期恰好一个Qwen 4B本地快照，实际为 {len(rows)}：{rows}")
    return rows[0].resolve()


if __name__ == "__main__":
    implementation.QWEN_ID = str(local_qwen_snapshot())
    implementation.main()

