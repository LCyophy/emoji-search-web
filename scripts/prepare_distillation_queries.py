#!/usr/bin/env python3
"""构建表情包检索蒸馏查询计划；不调用模型，不写源数据仓库。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

WORK = re.compile(r"上班|下班|工作|职场|公司|老板|领导|工位|加班|放假|假期|周末|打工|搬砖|社畜|牛马|摸鱼|工资|项目|需求|绩效|同事|辛苦|谢谢|感谢|麻烦|合作|验收|开会|邮件|汇报|方案|客户|请假")
POSITIVE = re.compile(r"谢谢|感谢|收到|(?<!不)好的|没问题|加油|合作|配合|支持|帮忙|确认|干得漂亮|做得很棒|很棒|优秀|顺利|完成|搞定|上线|验收|恭喜|辛苦(?:了|啦|各位|大家)|麻烦你|麻烦了|劳烦|不好意思")
NEGATIVE = re.compile(r"不想|讨厌|好烦|心烦|烦躁|崩溃|裂开|跑路|辞职|加班|无语|痛苦|摆烂|牛马|社畜|摸鱼|画饼|压榨|卖命|破班|资本家")
CONTROL = re.compile(r"[\x00-\x1f\x7f]")

POSITIVE_VARIANTS = [
    "谢谢，辛苦了", "感谢配合", "麻烦你帮我看一下", "收到，我来处理", "这个方案做得很棒",
    "合作愉快", "终于搞定了", "今天工作也要加油", "多亏你帮忙", "祝你工作顺利",
    "干得漂亮", "这波配合太默契了", "好消息，验收通过", "项目顺利上线", "劳烦继续跟进",
]
NEGATIVE_VARIANTS = [
    "社畜", "牛马的一天", "又要去公司卖命了", "今天不想搬砖", "周末终于可以躺平了",
    "被老板压榨的一天", "工位上灵魂出窍", "到点赶紧跑路", "老板又开始画饼了", "需求又改了",
    "加班加到怀疑人生", "领导一来我就假装忙", "假装很忙其实在等下班", "邮件一响心就凉了", "准点下班有错吗",
]
CONTRAST_VARIANTS = [
    "谢谢老板画的大饼", "谢谢你又给我加活", "辛苦你再改一版", "想上班", "不想上班",
    "开始工作", "终于下班", "假期开始", "假期结束", "期待开会", "开会走神",
    "真诚感谢", "阴阳怪气地感谢", "工作顺利", "工作把我整崩溃了",
]


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--general-replay", type=Path, required=True)
    p.add_argument("--workplace", type=Path, required=True)
    p.add_argument("--positive-workplace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--count", type=int, default=3200)
    p.add_argument("--seed", type=int, default=20260802)
    return p.parse_args()


def clean(value: object, limit: int = 96) -> str:
    text = CONTROL.sub("", " ".join(str(value or "").split())).strip()
    return text[:limit].strip()


def negative_paraphrases(text: str) -> list[str]:
    variants = []
    rules = [
        (r"上班|工作|打工|搬砖|卖命|社畜|牛马", ["又要去公司卖命了", "今天不想搬砖", "牛马的一天", "工位上灵魂出窍"]),
        (r"老板|领导|画饼|压榨|资本家", ["被老板压榨的一天", "老板又开始画饼了", "领导一来我就假装忙"]),
        (r"下班|到点|回家", ["到点赶紧跑路", "下班一分钟都不能等", "假装很忙其实在等下班"]),
        (r"加班", ["加班加到怀疑人生", "又是无偿加班的一天", "这个班一天也上不下去了"]),
        (r"摸鱼|划水|装忙", ["今天适合摸鱼", "假装很忙其实在等下班", "带薪摸鱼也是工作内容"]),
        (r"周五|周末|放假|假期|休息", ["周末终于可以躺平了", "终于熬到周五", "假期结束不想回公司"]),
        (r"需求|修改|返工|版本", ["需求又改了", "辛苦你再改一版", "看到需求变更我裂开了"]),
        (r"邮件|消息|通知", ["邮件一响心就凉了", "看到工作消息就焦虑", "下班后别再发消息"]),
    ]
    for pattern, rows in rules:
        if re.search(pattern, text): variants.extend(rows)
    return list(dict.fromkeys(variants))


def positive_paraphrases(text: str) -> list[str]:
    variants = []
    rules = [
        (r"谢谢|感谢|辛苦", ["谢谢，辛苦了", "感谢你的帮忙", "大家辛苦了", "多亏你帮忙"]),
        (r"收到|(?<!不)好的|没问题", ["收到，谢谢", "好的，我马上处理", "收到，我来搞定"]),
        (r"麻烦|帮忙|劳烦", ["麻烦你帮我看一下", "劳烦继续跟进", "有空帮我确认一下吗"]),
        (r"漂亮|很棒|优秀|厉害", ["干得漂亮", "这个方案做得很棒", "完成得非常漂亮"]),
        (r"合作|配合|支持", ["感谢配合", "合作愉快", "这波配合太默契了"]),
        (r"完成|搞定|上线|验收", ["终于搞定了", "项目顺利上线", "好消息，验收通过"]),
        (r"加油|顺利|恭喜", ["今天工作也要加油", "祝你工作顺利", "恭喜顺利完成"]),
    ]
    for pattern, rows in rules:
        if re.search(pattern, text):
            variants.extend(rows)
    return list(dict.fromkeys(variants))


def stable(value: str, seed: int) -> bytes:
    return hashlib.sha256(f"distill-v1:{seed}:{value}".encode()).digest()


def split_rows(path: Path, split: str) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["splits"].get(split, [])


def main() -> None:
    a = args()
    random.seed(a.seed)
    images = json.loads(a.index.read_text(encoding="utf-8"))
    replay = json.loads(a.general_replay.read_text(encoding="utf-8"))["queries"]
    excluded_images = {image_id for row in replay for image_id in row["relevant_image_ids"]}
    image_by_id = {image["id"]: image for image in images}
    candidates: dict[str, list[dict]] = {name: [] for name in ("general", "positive", "negative", "contrast")}
    seen: set[tuple[str, str, str]] = set()

    def add(bucket: str, query: str, image_id: str = "", source: str = "corpus", confidence: str = "known", known_text: str = "") -> None:
        query = clean(query)
        if not (2 <= len(query) <= 96) or image_id in excluded_images:
            return
        key = (bucket, query.lower(), image_id)
        if key in seen:
            return
        seen.add(key)
        candidates[bucket].append({
            "query": query, "bucket": bucket, "known_positive_image_id": image_id,
            "source": source, "positive_confidence": confidence, "known_positive_text": clean(known_text),
        })

    for image in images:
        image_id = image["id"]
        if image_id in excluded_images:
            continue
        fields = [
            clean(image.get("ocr_text_clean")), clean(image.get("filename_text_clean")),
            clean(image.get("vision_text_clean")),
        ]
        for text in fields:
            if not text:
                continue
            if WORK.search(text):
                has_positive, has_negative = bool(POSITIVE.search(text)), bool(NEGATIVE.search(text))
                if has_positive and has_negative:
                    add("contrast", text, image_id, "corpus-pragmatic-contrast", "known", text)
                    add("contrast", f"表面客气其实很不满：{text}", image_id, "corpus-pragmatic-contrast", "known", text)
                    add("contrast", f"这句话是在反讽：{text}", image_id, "corpus-pragmatic-contrast", "known", text)
                    add("contrast", f"听起来客气其实不满：{text}", image_id, "corpus-pragmatic-contrast", "known", text)
                    add("contrast", f"这是阴阳怪气：{text}", image_id, "corpus-pragmatic-contrast", "known", text)
                    add("contrast", f"并不是真的感谢：{text}", image_id, "corpus-pragmatic-contrast", "known", text)
                elif has_positive:
                    add("positive", text, image_id, "corpus-field", "known", text)
                    for paraphrase in positive_paraphrases(text):
                        add("positive", paraphrase, image_id, "controlled-positive-paraphrase", "known", text)
                        add("positive", f"工作上想说：{paraphrase}", image_id, "controlled-positive-paraphrase", "known", text)
                        add("positive", f"想对同事说：{paraphrase}", image_id, "controlled-positive-paraphrase", "known", text)
                        add("positive", f"对团队说：{paraphrase}", image_id, "controlled-positive-paraphrase", "known", text)
                        add("positive", f"礼貌地说：{paraphrase}", image_id, "controlled-positive-paraphrase", "known", text)
                    add("contrast", f"真诚地表达：{text}", image_id, "positive-side-contrast", "known", text)
                    add("contrast", f"不是反讽，是真心的：{text}", image_id, "positive-side-contrast", "known", text)
                    add("contrast", f"真心感谢同事：{text}", image_id, "positive-side-contrast", "known", text)
                    add("contrast", f"这是正向鼓励：{text}", image_id, "positive-side-contrast", "known", text)
                    add("contrast", f"这是礼貌协作：{text}", image_id, "positive-side-contrast", "known", text)
                    add("contrast", f"没有阴阳怪气：{text}", image_id, "positive-side-contrast", "known", text)
                    add("contrast", f"这是认真表扬：{text}", image_id, "positive-side-contrast", "known", text)
                else:
                    add("negative", text, image_id, "corpus-field", "known", text)
                    for paraphrase in negative_paraphrases(text):
                        add("negative", paraphrase, image_id, "controlled-negative-paraphrase", "known", text)
            else:
                add("general", text, image_id, "corpus-field", "known", text)

    # 只使用 development 查询；validation/test 在训练前冻结且绝不进入训练计划。
    for row in split_rows(a.workplace, "development"):
        add("negative", row["query"], source=f"development:{row['id']}", confidence="teacher")
    for row in split_rows(a.positive_workplace, "development"):
        bucket = "contrast" if "contrast" in row.get("kind", "") else "positive"
        add(bucket, row["query"], source=f"development:{row['id']}", confidence="teacher")
    for query in POSITIVE_VARIANTS:
        add("positive", query, source="curated-paraphrase", confidence="teacher")
    for query in NEGATIVE_VARIANTS:
        add("negative", query, source="curated-paraphrase", confidence="teacher")
    for query in CONTRAST_VARIANTS:
        add("contrast", query, source="curated-contrast", confidence="teacher")

    quotas = {
        "general": round(a.count * 0.35), "positive": round(a.count * 0.25),
        "negative": round(a.count * 0.25), "contrast": a.count - round(a.count * 0.85),
    }
    selected: list[dict] = []
    used_images: dict[str, Counter[str]] = {name: Counter() for name in quotas}
    for bucket, quota in quotas.items():
        ordered = sorted(candidates[bucket], key=lambda row: (
            0 if row["source"].startswith(("development:", "curated-")) else 1,
            stable(f"{bucket}:{row['query']}:{row['known_positive_image_id']}", a.seed),
        ))
        chosen = []
        # 已知图片每张最多贡献 2 个训练查询，避免某个角色或 OCR 长图主导。
        for row in ordered:
            image_id = row["known_positive_image_id"]
            image_limit = {"general": 2, "positive": 12, "negative": 3, "contrast": 8}[bucket]
            if image_id and used_images[bucket][image_id] >= image_limit:
                continue
            chosen.append(row)
            if image_id:
                used_images[bucket][image_id] += 1
            if len(chosen) >= quota:
                break
        # 小桶不足时允许稳定重复查询，但记录 repeat，候选监督阶段会挖不同困难负例。
        base = list(chosen)
        repeat = 1
        while len(chosen) < quota and base:
            for row in base:
                clone = dict(row, repeat=repeat)
                chosen.append(clone)
                if len(chosen) >= quota:
                    break
            repeat += 1
        selected.extend(chosen[:quota])

    random.Random(a.seed).shuffle(selected)
    for index, row in enumerate(selected, 1):
        row["id"] = f"train-{index:05d}"
        row["split"] = "train"
    query_fingerprint = hashlib.sha256(json.dumps(selected, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    payload = {
        "schema_version": 1, "seed": a.seed, "query_fingerprint": query_fingerprint,
        "excluded_general_replay_images": len(excluded_images), "queries": selected,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = Counter(row["bucket"] for row in selected)
    report = {
        "schema_version": 1, "query_fingerprint": query_fingerprint,
        "counts": counts, "known_positive": sum(bool(row["known_positive_image_id"]) for row in selected),
        "teacher_selected_positive": sum(not row["known_positive_image_id"] for row in selected),
        "excluded_general_replay_images": len(excluded_images),
        "validation_or_test_queries_in_training": 0,
        "candidate_pool_sizes": {key: len(value) for key, value in candidates.items()},
        "source_image_count": len(image_by_id),
    }
    a.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
