#!/usr/bin/env python3
"""合并模型候选，生成隐藏来源的人工相关性标注池。"""

import argparse
import hashlib
import json
from pathlib import Path


def args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--bge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", default="emoji-search-20260802")
    return parser.parse_args()


def variant(report, index):
    return {row["id"]: row for row in report["reports"][0]["variants"][index]["queries"]}


def main():
    config = args()
    qwen = json.loads(config.qwen.read_text(encoding="utf-8"))
    bge = json.loads(config.bge.read_text(encoding="utf-8"))
    systems = {
        "qwen-1024": variant(qwen, 0),
        "qwen-512": variant(qwen, 1),
        "bge-512": variant(bge, 0),
    }
    query_ids = [
        row["id"] for row in systems["qwen-1024"].values()
        if row["split"] in config.splits
    ]
    pool, key = [], {"schema_version": 1, "systems": list(systems), "queries": {}}
    for query_id in query_ids:
        query = systems["qwen-1024"][query_id]
        candidates, provenance = {}, {}
        for system, rows in systems.items():
            for hit in rows[query_id]["results"][:config.top_k]:
                candidates.setdefault(hit["id"], {
                    "id": hit["id"], "ocr": hit["ocr"], "filename": hit["filename"],
                    "vision": hit["vision"], "output_path": hit["output_path"], "relevance": None,
                })
                provenance.setdefault(hit["id"], {})[system] = hit["rank"]
        ordered = sorted(
            candidates.values(),
            key=lambda hit: hashlib.sha256(f"{config.seed}:{query_id}:{hit['id']}".encode()).digest(),
        )
        pool.append({
            "id": query_id, "split": query["split"], "query": query["query"],
            "intent": query["intent"], "kind": query["kind"], "candidates": ordered,
        })
        key["queries"][query_id] = provenance
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.key.parent.mkdir(parents=True, exist_ok=True)
    config.output.write_text(json.dumps({
        "schema_version": 1,
        "rubric": {"3": "可直接发送，意图和情绪匹配", "2": "主题正确但有轻微偏差", "1": "仅宽泛相关", "0": "无关或字面歧义"},
        "queries": pool,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    config.key.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"queries={len(pool)}, candidates={sum(len(row['candidates']) for row in pool)}")


if __name__ == "__main__":
    main()
