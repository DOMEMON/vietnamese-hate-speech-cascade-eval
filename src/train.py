from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .alignment import encode_aligned
from .model import JournalPAC, joint_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from audit_common import read_json, sha256, within, write_json


class Tensors(Dataset):
    def __init__(self, tensors):
        self.values = tensors

    def __len__(self):
        return len(self.values["input_ids"])

    def __getitem__(self, index):
        return {key: value[index] for key, value in self.values.items()}


def stable_subset(rows, limit, seed, stratify=False):
    def rank(row):
        return hashlib.sha256(f"{seed}:{row['row_id']}".encode()).hexdigest()
    if not limit or len(rows) <= limit:
        return sorted(rows, key=rank)
    if not stratify:
        return sorted(rows, key=rank)[:limit]
    counts = Counter(row["main_label"] for row in rows)
    quotas = {label: max(1, math.floor(limit * count / len(rows))) for label, count in counts.items()}
    while sum(quotas.values()) < limit:
        label = max(counts, key=lambda k: limit * counts[k] / len(rows) - quotas[k])
        quotas[label] += 1
    while sum(quotas.values()) > limit:
        label = max(quotas, key=quotas.get)
        quotas[label] -= 1
    selected = []
    for label in sorted(counts):
        selected.extend(sorted([r for r in rows if r["main_label"] == label], key=rank)[:quotas[label]])
    return sorted(selected, key=rank)


def read_views(config):
    data_dir = within(ROOT, ROOT / config["data_dir"])
    manifest = read_json(data_dir / "manifest.json")
    if manifest["protocol_id"] != config["protocol_id"]:
        raise ValueError("Protocol mismatch")
    views, fingerprints = {}, {}
    for name, limit in (("train", config["train_limit"]), ("dev", config["dev_limit"]),
                        ("targets_dev", config["aux_dev_limit"]), ("spans_dev", config["aux_dev_limit"])):
        entry = manifest["files"][name]
        path = within(data_dir, ROOT / entry["path"])
        if sha256(path) != entry["sha256"]:
            raise ValueError("Derived view hash mismatch")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        views[name] = stable_subset(rows, limit, config["subset_seed"], name in {"train", "dev"})
        fingerprints[name] = hashlib.sha256(json.dumps([r["row_id"] for r in views[name]]).encode()).hexdigest()
    train_groups = {r["group_id"] for r in views["train"]}
    if any(r["group_id"] in train_groups for name, rows in views.items() if name != "train" for r in rows):
        raise ValueError("Training overlaps a development task")
    if len(views["train"]) == 0 or len(views["dev"]) == 0:
        raise ValueError("Empty training/development set")
    return views, fingerprints, sha256(data_dir / "manifest.json")


def encode_views(views, fingerprints, config):
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], revision=config["model_revision"],
                                             local_files_only=config["local_files_only"], use_fast=False)
    datasets, audits = {}, {}
    for name, rows in views.items():
        identity = {"rows": fingerprints[name], "revision": config["model_revision"],
                    "max_length": config["max_length"], "alignment_sha256": sha256(ROOT / "src/alignment.py"),
                    "contents": hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}
        cache_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        cache = ROOT / "data/cache/pilot_v1" / f"{name}_{cache_id}.pt"
        audit_path = cache.with_suffix(".json")
        if cache.exists() and audit_path.exists():
            encoded = torch.load(cache, map_location="cpu", weights_only=True)
            audit = read_json(audit_path)
        else:
            encoded_rows, alignment = [], []
            for row in rows:
                payload, entry = encode_aligned(row, tokenizer, config["max_length"])
                encoded_rows.append(payload)
                alignment.append(entry)
            encoded = {key: torch.tensor([r[key] for r in encoded_rows], dtype=torch.long) for key in encoded_rows[0]}
            audit = {"cache_identity": identity, "rows": len(rows),
                     "issue_counts": dict(Counter(r["issue"] for r in alignment if r["issue"])),
                     "truncated_rows": sum(r["truncated"] for r in alignment),
                     "span_annotation_rows": sum(r["span_available"] for r in alignment),
                     "span_aligned_rows": int(encoded["span_labels"].ne(-100).any(-1).sum()),
                     "positive_span_tokens": int(encoded["span_labels"].eq(1).sum()),
                     "target_annotation_rows": int(encoded["target_labels"][:, 0].ge(0).sum()),
                     "main_counts": dict(Counter(r["main_label"] for r in rows)),
                     "token_id_parity_verified": True}
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(encoded, cache)
            write_json(audit_path, audit)
        datasets[name], audits[name] = Tensors(encoded), audit
    return datasets, audits


def scores(gold, predicted, labels):
    p, r, f, support = precision_recall_fscore_support(gold, predicted, labels=labels, zero_division=0)
    return {"macro_f1": float(f.mean()), "accuracy": float(accuracy_score(gold, predicted)),
            "per_class": [{"label": int(k), "precision": float(a), "recall": float(b),
                           "f1": float(c), "support": int(d)} for k, a, b, c, d in zip(labels, p, r, f, support)],
            "confusion_matrix": confusion_matrix(gold, predicted, labels=labels).tolist()}


@torch.no_grad()
def evaluate(model, dataset, config, device, task="main"):
    model.eval()
    gold, predicted = [], []
    target_gold, target_pred = [[] for _ in range(5)], [[] for _ in range(5)]
    for cpu in DataLoader(dataset, batch_size=config["eval_batch_size"]):
        batch = {key: value.to(device) for key, value in cpu.items()}
        with autocast(config, device):
            outputs = model(batch["input_ids"], batch["attention_mask"])
        if task == "targets":
            if "targets" not in outputs:
                return {"status": "head_not_present"}
            preds = outputs["targets"].argmax(-1).cpu()
            for t in range(5):
                valid = cpu["target_labels"][:, t].ge(0)
                target_gold[t].extend(cpu["target_labels"][valid, t].tolist())
                target_pred[t].extend(preds[valid, t].tolist())
        else:
            out_name, label_name = ("main", "main_labels") if task == "main" else ("spans", "span_labels")
            if out_name not in outputs:
                return {"status": "head_not_present"}
            valid = cpu[label_name].ge(0)
            gold.extend(cpu[label_name][valid].tolist())
            predicted.extend(outputs[out_name].argmax(-1).cpu()[valid].tolist())
    if task == "targets":
        per_target = [scores(g, p, [0, 1, 2, 3]) if g else {"status": "no_support"}
                      for g, p in zip(target_gold, target_pred)]
        return {"per_target": per_target, "target_macro_f1": float(np.mean([s["macro_f1"] for s in per_target if "macro_f1" in s])),
                "absent_classes_receive_zero_f1": True}
    if not gold:
        return {"status": "no_aligned_labels"}
    result = scores(gold, predicted, [0, 1, 2] if task == "main" else [0, 1])
    if task == "spans":
        result["metric_scope"] = "Aligned subword token diagnostic, not native character/span F1"
    return result


def autocast(config, device):
    if device.type == "cpu" or config["mixed_precision"] == "none":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if config["mixed_precision"] == "bf16" else torch.float16)


def main():
    parser = argparse.ArgumentParser(description="Development-only controlled PAC pilot")
    parser.add_argument("--config", default="configs/pilot_v1.json")
    parser.add_argument("--variant", required=True, choices=["pac", "multitask", "target_attention"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = within(ROOT, ROOT / args.config)
    config = read_json(config_path)
    if config["test_evaluation_allowed"]:
        raise ValueError("Pilot must not enable test evaluation")
    if args.seed not in config["seeds"]:
        raise ValueError("Seed is outside the declared protocol")
    if args.smoke:
        config.update({"train_limit": 24, "dev_limit": 12, "aux_dev_limit": 12,
                       "epochs": 1, "output_dir": "experiments/smoke_v1"})
    destination = within(ROOT, ROOT / config["output_dir"] / f"{args.variant}_seed{args.seed}")
    if (destination / "result.json").exists():
        raise ValueError("Completed run exists; use the suite runner to validate and skip it")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info()
        if free < config["min_free_gpu_gib"] * 1024**3:
            raise RuntimeError("Not enough free GPU memory for the declared pilot")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    views, fingerprints, data_sha = read_views(config)
    datasets, alignment = encode_views(views, fingerprints, config)
    if args.variant != "pac" and (alignment["train"]["target_annotation_rows"] == 0
                                 or alignment["train"]["positive_span_tokens"] == 0):
        raise ValueError("Pilot subset lacks usable auxiliary supervision")
    model = JournalPAC(config, args.variant).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    encoder_params = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    head_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW([{"params": encoder_params, "lr": config["encoder_lr"]},
                                  {"params": head_params, "lr": config["head_lr"]}], weight_decay=config["weight_decay"])
    loader = DataLoader(datasets["train"], batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    total_steps = math.ceil(len(loader) / config["grad_accum"]) * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * config["warmup_ratio"]), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["mixed_precision"] == "fp16")
    main_counts = torch.bincount(datasets["train"].values["main_labels"], minlength=3).float()
    span_y = datasets["train"].values["span_labels"]
    positive_weight = min(config["span_positive_weight_cap"], float(span_y.eq(0).sum()) / max(1, int(span_y.eq(1).sum())))
    span_weights = torch.tensor([1.0, positive_weight], device=device)
    metadata = {"config": config, "config_sha256": sha256(config_path), "data_manifest_sha256": data_sha,
        "variant": args.variant, "seed": args.seed, "subset_fingerprints": fingerprints, "alignment": alignment,
        "parameters": parameters, "trainable_parameters": trainable, "span_positive_weight_train_only": positive_weight,
        "torch_version": torch.__version__, "device": str(device), "code_sha256": {
            f: sha256(ROOT / f) for f in ("src/train.py", "src/model.py", "src/alignment.py")},
        "test_loaded": False, "smoke_only": args.smoke}
    write_json(destination / "metadata.json", metadata)
    started, best, history = time.monotonic(), -1.0, []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        weights = None
        if epoch >= config["drw_start_epoch"]:
            beta = config["cb_beta"]
            w = (1.0 - beta) / (1.0 - beta ** main_counts.clamp_min(1))
            weights = (w / w.mean()).to(device)
        losses = []
        for index, cpu in enumerate(loader):
            batch = {key: value.to(device) for key, value in cpu.items()}
            group_start = index // config["grad_accum"] * config["grad_accum"]
            accumulation_size = min(config["grad_accum"], len(loader) - group_start)
            with autocast(config, device):
                first = model(batch["input_ids"], batch["attention_mask"])
                second = model(batch["input_ids"], batch["attention_mask"])
                loss = joint_loss(first, second, batch, config, weights, span_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite joint loss")
            scaler.scale(loss / accumulation_size).backward()
            losses.append(float(loss.detach()))
            if (index + 1) % config["grad_accum"] == 0 or index + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        metric = evaluate(model, datasets["dev"], config, device)
        entry = {"epoch": epoch, "mean_training_loss": float(np.mean(losses)), "primary_dev": metric,
                 "elapsed_seconds": round(time.monotonic() - started, 2), "drw_active": weights is not None}
        history.append(entry)
        write_json(destination / "history.json", history)
        if metric["macro_f1"] > best:
            best = metric["macro_f1"]
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(state, destination / "best_model.pt")
        print(json.dumps({"variant": args.variant, "seed": args.seed, "epoch": epoch,
                          "dev_macro_f1": round(metric["macro_f1"], 5), "elapsed_seconds": entry["elapsed_seconds"]}), flush=True)
    model.load_state_dict(torch.load(destination / "best_model.pt", map_location="cpu", weights_only=True))
    result = {"variant": args.variant, "seed": args.seed, "best_epoch": max(history, key=lambda h: h["primary_dev"]["macro_f1"])["epoch"],
        "primary_dev": evaluate(model, datasets["dev"], config, device),
        "target_dev": evaluate(model, datasets["targets_dev"], config, device, "targets"),
        "span_dev": evaluate(model, datasets["spans_dev"], config, device, "spans"),
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else None,
        "elapsed_seconds": round(time.monotonic() - started, 2), "test_loaded": False,
        "interpretation": "Compatibility smoke only" if args.smoke else "Small-subset development pilot; no generalization or significance claim",
        "smoke_only": args.smoke}
    write_json(destination / "result.json", result)


if __name__ == "__main__":
    main()
