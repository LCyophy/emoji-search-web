#!/usr/bin/env python3
"""从公开索引构建非职场基础检索冻结回放锚点。"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

WORK = re.compile(r"上班|下班|工作|职场|公司|老板|领导|工位|加班|放假|假期|周末|打工|搬砖|社畜|牛马|摸鱼|工资|项目|需求|绩效|同事|辛苦|谢谢|感谢|麻烦|合作|验收")
ASCII = re.compile(r"[A-Za-z]{2,}")


def clean(value):
    return " ".join(str(value or "").split()).strip()


def stable(item):
    return hashlib.sha256(f"general-replay-v1:{item['image_id']}:{item['query']}".encode()).digest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300)
    args = parser.parse_args()
    images = json.loads(args.index.read_text(encoding="utf-8"))
    buckets = {"ocr_exact": [], "filename_exact": [], "semantic_tag": [], "bilingual": []}
    seen = set()
    for image in images:
        image_id = image["id"]
        category = clean(image.get("category_text_clean")) or "root"
        values = [
            ("ocr_exact", clean(image.get("ocr_text_clean"))),
            ("filename_exact", clean(image.get("filename_text_clean"))),
        ]
        semantic = []
        for key in ("emotion", "objects", "tags"):
            raw = image.get(key, [])
            semantic.extend(raw if isinstance(raw, list) else [raw])
        values.extend(("semantic_tag", clean(value)) for value in semantic)
        joined = " ".join((clean(image.get("ocr_text_clean")), clean(image.get("filename_text_clean"))))
        if ASCII.search(joined):
            values.append(("bilingual", joined[:64]))
        for kind, query in values:
            if not (2 <= len(query) <= 64) or WORK.search(query):
                continue
            key = (kind, query.lower())
            if key in seen:
                continue
            seen.add(key)
            buckets[kind].append({
                "query": query, "kind": kind, "image_id": image_id,
                "category": category, "output_path": image.get("output_path", ""),
            })
    quotas = {"ocr_exact": 100, "filename_exact": 80, "semantic_tag": 90, "bilingual": 30}
    selected = []
    category_counts = Counter()
    used_images = set()
    for kind, quota in quotas.items():
        for item in sorted(buckets[kind], key=stable):
            if category_counts[item["category"]] >= 4 or item["image_id"] in used_images:
                continue
            selected.append(item)
            used_images.add(item["image_id"])
            category_counts[item["category"]] += 1
            if sum(row["kind"] == kind for row in selected) >= quota:
                break
    selected = sorted(selected, key=stable)[:args.count]
    rows = []
    for index, item in enumerate(selected):
        rows.append({
            "id": f"general-{index + 1:04d}",
            "split": "validation" if int(hashlib.sha256(item["image_id"].encode()).hexdigest(), 16) % 2 == 0 else "test",
            **item,
            "relevant_image_ids": [item["image_id"]],
        })
    payload = {
        "schema_version": 1,
        "frozen_at": "2026-08-02",
        "purpose": "防止职场蒸馏破坏非职场基础检索；已知正例用于回归下界",
        "image_group_must_be_excluded_from_training": True,
        "queries": rows,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(Counter(row["kind"] for row in rows), "total", len(rows))


if __name__ == "__main__":
    main()


