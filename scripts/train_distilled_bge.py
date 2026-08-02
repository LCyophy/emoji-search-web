#!/usr/bin/env python3
"""训练双教师约束的 BGE-small 表情包检索学生。"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "BAAI/bge-small-zh-v1.5"
BUCKETS = ["general", "positive", "negative", "contrast"]


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--supervision", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1.5e-5)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--last-layers", type=int, default=2)
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--positive-info-weight", type=float, default=0.0)
    p.add_argument("--base-guard-all", action="store_true")
    p.add_argument("--base-embedding-weight", type=float, default=0.0, help="对查询和全部候选文档施加基础 BGE 向量保持约束")
    p.add_argument("--teacher-delta-scale", type=float, default=1.0, help="教师相对基础模型的排序增量比例")
    p.add_argument("--sample-buckets", nargs="*", choices=BUCKETS, default=BUCKETS)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20260802)
    return p.parse_args()


class Groups(Dataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray):
        self.data, self.indices = data, indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict:
        index = int(self.indices[item])
        return {
            "query": str(self.data["queries"][index]),
            "documents": [str(value) for value in self.data["candidate_texts"][index]],
            "teacher": torch.from_numpy(self.data["teacher_scores"][index].astype(np.float32)),
            "base": torch.from_numpy(self.data["base_scores"][index].astype(np.float32)),
            "grades": torch.from_numpy(self.data["grades"][index].astype(np.float32)),
            "bucket": int(self.data["buckets"][index]),
            "base_query": torch.from_numpy(self.data["base_query_embeddings"][index].astype(np.float32)),
            "base_documents": torch.from_numpy(self.data["base_candidate_embeddings"][index].astype(np.float32)),
        }


def collate(rows: list[dict]) -> dict:
    return {
        "queries": [row["query"] for row in rows],
        "documents": [doc for row in rows for doc in row["documents"]],
        "candidate_count": len(rows[0]["documents"]),
        "teacher": torch.stack([row["teacher"] for row in rows]),
        "base": torch.stack([row["base"] for row in rows]),
        "grades": torch.stack([row["grades"] for row in rows]),
        "buckets": torch.tensor([row["bucket"] for row in rows]),
        "base_query": torch.stack([row["base_query"] for row in rows]),
        "base_documents": torch.stack([row["base_documents"] for row in rows]),
    }


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def encode(model, tokenizer, texts: list[str], max_length: int) -> torch.Tensor:
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")
    return F.normalize(model(**batch).last_hidden_state[:, 0].float(), p=2, dim=1)


def masked_kl(student: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, temperature: float) -> torch.Tensor:
    if not bool(mask.any()):
        return student.sum() * 0
    log_student = F.log_softmax(student[mask] / temperature, dim=1)
    target_prob = F.softmax(target[mask] / temperature, dim=1)
    return F.kl_div(log_student, target_prob, reduction="batchmean")


def losses(model, tokenizer, batch: dict, max_length: int, temperature: float, positive_info_weight: float, base_guard_all: bool = False, base_embedding_weight: float = 0.0, teacher_delta_scale: float = 1.0) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    batch_size, candidates = len(batch["queries"]), batch["candidate_count"]
    query = encode(model, tokenizer, batch["queries"], max_length)
    documents = encode(model, tokenizer, batch["documents"], max_length).reshape(batch_size, candidates, -1)
    scores = torch.einsum("bd,bkd->bk", query, documents)
    device = scores.device
    teacher, base = batch["teacher"].to(device), batch["base"].to(device)
    grades, buckets = batch["grades"].to(device), batch["buckets"].to(device)
    general = buckets == 0
    positive = buckets == 1
    domain = buckets >= 2
    base_guarded = torch.ones_like(buckets, dtype=torch.bool) if base_guard_all else (general | positive)
    info_rows = F.cross_entropy(scores / temperature, torch.zeros(batch_size, dtype=torch.long, device=device), reduction="none")
    info_mask = ~positive
    info = info_rows[info_mask].mean() if bool(info_mask.any()) else scores.sum() * 0
    if positive_info_weight > 0 and bool(positive.any()): info = info + positive_info_weight * info_rows[positive].mean()
    teacher_target = base + teacher_delta_scale * (teacher - base)
    teacher_kl = masked_kl(scores, teacher_target, domain, temperature)
    base_kl = masked_kl(scores, base, base_guarded, temperature)
    grade_gap = (grades[:, :1] - grades[:, 1:]).clamp_min(0)
    required_margin = 0.05 + grade_gap * 0.04
    margin = F.relu(required_margin - scores[:, :1] + scores[:, 1:])
    valid_margin = (grade_gap > 0) & (~positive[:, None])
    graded = margin[valid_margin].mean() if bool(valid_margin.any()) else scores.sum() * 0
    base_query = F.normalize(batch["base_query"].to(device), p=2, dim=1)
    base_document = F.normalize(batch["base_documents"][:, 0].to(device), p=2, dim=1)
    if bool(base_guarded.any()):
        anchor = ((1 - (query[base_guarded] * base_query[base_guarded]).sum(1)).mean()
                  + (1 - (documents[base_guarded, 0] * base_document[base_guarded]).sum(1)).mean()) / 2
        base_all_query = base_query[base_guarded]
        base_all_documents = F.normalize(batch["base_documents"].to(device)[base_guarded], p=2, dim=2)
        all_anchor = ((1 - (query[base_guarded] * base_all_query).sum(1)).mean()
                      + (1 - (documents[base_guarded] * base_all_documents).sum(2)).mean()) / 2
    else:
        anchor = scores.sum() * 0
        all_anchor = scores.sum() * 0
    total = 0.35 * info + 0.25 * teacher_kl + 0.15 * graded + 0.15 * base_kl + 0.10 * anchor + base_embedding_weight * all_anchor
    top1 = (scores.argmax(1) == 0).float().mean()
    return total, {"info": info, "teacher_kl": teacher_kl, "graded": graded, "base_kl": base_kl, "anchor": anchor, "all_anchor": all_anchor, "top1": top1}


@torch.inference_mode()
def evaluate(model, tokenizer, loader: DataLoader, args: argparse.Namespace) -> dict[str, float]:
    model.eval(); totals: dict[str, float] = {}; count = 0
    for batch in loader:
        total, parts = losses(model, tokenizer, batch, args.max_length, args.temperature, args.positive_info_weight, args.base_guard_all, args.base_embedding_weight, args.teacher_delta_scale)
        values = {"loss": total, **parts}
        size = len(batch["queries"]); count += size
        for key, value in values.items(): totals[key] = totals.get(key, 0.0) + float(value) * size
    return {key: value / max(1, count) for key, value in totals.items()}


def main() -> None:
    a = arguments(); set_seed(a.seed)
    if not torch.cuda.is_available(): raise RuntimeError("未检测到 CUDA")
    raw = np.load(a.supervision, allow_pickle=True)
    data = {key: raw[key] for key in raw.files}
    train_indices = np.flatnonzero(data["split"] == 0)
    validation_indices = np.flatnonzero(data["split"] == 1)
    allowed = np.asarray([BUCKETS.index(name) for name in a.sample_buckets])
    train_indices = train_indices[np.isin(data["buckets"][train_indices], allowed)]
    validation_indices = validation_indices[np.isin(data["buckets"][validation_indices], allowed)]
    train_buckets = data["buckets"][train_indices]
    frequencies = np.bincount(train_buckets, minlength=len(BUCKETS))
    weights = np.asarray([1 / max(1, frequencies[value]) for value in train_buckets], dtype=np.float64)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_indices), replacement=True, generator=torch.Generator().manual_seed(a.seed))
    train_loader = DataLoader(Groups(data, train_indices), batch_size=a.batch_size, sampler=sampler, collate_fn=collate, num_workers=0)
    validation_loader = DataLoader(Groups(data, validation_indices), batch_size=a.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    tokenizer = AutoTokenizer.from_pretrained(a.model, cache_dir=a.cache_dir, local_files_only=True)
    model = AutoModel.from_pretrained(a.model, cache_dir=a.cache_dir, local_files_only=True).cuda()
    for parameter in model.parameters(): parameter.requires_grad = False
    layers = model.encoder.layer
    for layer in layers[-a.last_layers:]:
        for parameter in layer.parameters(): parameter.requires_grad = True
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=a.learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * a.epochs
    warmup = max(1, round(total_steps * 0.05))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / warmup, max(0.0, (total_steps - step) / max(1, total_steps - warmup))))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = math.inf
    started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, a.epochs + 1):
        model.train(); epoch_started = time.perf_counter(); running = {}; seen = 0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total, parts = losses(model, tokenizer, batch, a.max_length, a.temperature, a.positive_info_weight, a.base_guard_all, a.base_embedding_weight, a.teacher_delta_scale)
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step(); scheduler.step()
            size = len(batch["queries"]); seen += size
            for key, value in {"loss": total, **parts}.items(): running[key] = running.get(key, 0.0) + float(value.detach()) * size
            if step % 25 == 0:
                print(f"epoch={epoch} step={step}/{len(train_loader)} loss={float(total):.5f}", flush=True)
        train_metrics = {key: value / seen for key, value in running.items()}
        validation_metrics = evaluate(model, tokenizer, validation_loader, a)
        record = {"epoch": epoch, "seconds": round(time.perf_counter() - epoch_started, 2), "train": train_metrics, "validation": validation_metrics}
        history.append(record); print(json.dumps(record, ensure_ascii=False), flush=True)
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            model.save_pretrained(a.output_dir / "best", safe_serialization=True)
            tokenizer.save_pretrained(a.output_dir / "best")
    report = {
        "model": a.model, "seed": a.seed, "epochs": a.epochs, "learning_rate": a.learning_rate, "positive_info_weight": a.positive_info_weight, "base_guard_all": a.base_guard_all, "base_embedding_weight": a.base_embedding_weight, "teacher_delta_scale": a.teacher_delta_scale, "sample_buckets": a.sample_buckets,
        "last_layers_unfrozen": a.last_layers, "trainable_parameters": sum(p.numel() for p in trainable),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "train_rows": len(train_indices), "validation_rows": len(validation_indices),
        "bucket_frequencies": {BUCKETS[i]: int(value) for i, value in enumerate(frequencies)},
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(), "best_validation_loss": best_loss,
        "history": history,
    }
    (a.output_dir / "training-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
