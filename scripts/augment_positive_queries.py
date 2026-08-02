#!/usr/bin/env python3
"""从人工绑定的正向/通用意图组生成不泄漏测试集的训练增强查询。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


TEMPLATES = (
    "{query}",
    "在工作群里回复：{query}",
    "我想发个表情表达：{query}",
    "这种时候想说：{query}",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--curated", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.curated.read_text(encoding="utf-8"))
    rows = []
    for group in source["groups"]:
        if group["bucket"] not in {"positive", "general"}:
            continue
        for template in TEMPLATES:
            for query in group["queries"]:
                rendered = template.format(query=query)
                if len(rendered) < 2:
                    continue
                row_id = f"aug-{group['id']}-{hashlib.sha1(rendered.encode()).hexdigest()[:8]}"
                rows.append({
                    "id": row_id,
                    "query": rendered,
                    "bucket": group["bucket"],
                    "source": "positive-augmentation-v1",
                    "positive_confidence": "known",
                    "known_positive_image_id": group["positive"]["image_id"],
                    "known_positive_field": group["positive"]["field"],
                    "known_positive_text": group["positive"]["text"],
                    "intent": group["intent"],
                    "scenario": group["scenario"],
                })
    dedup = {row["query"].lower(): row for row in rows}
    queries = list(dedup.values())
    payload = {
        "schema_version": 1,
        "version": "positive-augmentation-v1",
        "query_fingerprint": hashlib.sha256("\n".join(row["query"] for row in queries).encode()).hexdigest(),
        "queries": queries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(queries), "groups": len({row['scenario'] for row in queries})}, ensure_ascii=False))


if __name__ == "__main__":
    main()
