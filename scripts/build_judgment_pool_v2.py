#!/usr/bin/env python3
"""生成包含 Qwen 4B 主教师的隐藏来源标注候选池。"""

import argparse
import hashlib
import json
from pathlib import Path


def load_variant(path: Path, variant_index: int = 0):
    report = json.loads(path.read_text(encoding="utf-8"))
    return {row["id"]: row for row in report["reports"][0]["variants"][variant_index]["queries"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen4", type=Path, required=True)
    parser.add_argument("--qwen06", type=Path, required=True)
    parser.add_argument("--bge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    config = parser.parse_args()
    systems = {
        "qwen-4b-2560": load_variant(config.qwen4),
        "qwen-06b-1024": load_variant(config.qwen06),
        "bge-512": load_variant(config.bge),
    }
    query_ids = [row["id"] for row in systems["qwen-4b-2560"].values() if row["split"] in ("validation", "test")]
    pool, key = [], {"schema_version": 2, "systems": list(systems), "queries": {}}
    for query_id in query_ids:
        query = systems["qwen-4b-2560"][query_id]
        candidates, provenance = {}, {}
        for system, rows in systems.items():
            for hit in rows[query_id]["results"][:config.top_k]:
                candidates.setdefault(hit["id"], {
                    "id": hit["id"], "ocr": hit["ocr"], "filename": hit["filename"],
                    "vision": hit["vision"], "output_path": hit["output_path"], "relevance": None,
                })
                provenance.setdefault(hit["id"], {})[system] = hit["rank"]
        ordered = sorted(candidates.values(), key=lambda hit: hashlib.sha256(
            f"emoji-search-4b-20260802:{query_id}:{hit['id']}".encode()
        ).digest())
        pool.append({
            "id": query_id, "split": query["split"], "query": query["query"],
            "intent": query["intent"], "kind": query["kind"], "candidates": ordered,
        })
        key["queries"][query_id] = provenance
    config.output.write_text(json.dumps({
        "schema_version": 2,
        "rubric": {"3": "可直接发送，意图和情绪匹配", "2": "主题正确但有轻微偏差", "1": "仅宽泛相关", "0": "无关或字面歧义"},
        "queries": pool,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    config.key.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"queries={len(pool)}, candidates={sum(len(row['candidates']) for row in pool)}")


if __name__ == "__main__":
    main()
