from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import get_linear_schedule_with_warmup

from .model import JournalPAC, joint_loss
from .train import ROOT, autocast, encode_views, evaluate, read_json, read_views, sha256, within, write_json

CODE_FILES = ("src/train_full.py", "src/train.py", "src/model.py", "src/alignment.py")


def code_hashes():
    return {name: sha256(ROOT / name) for name in CODE_FILES}


def atomic_save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def capture_rng():
    engine, keys, position, gaussian, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": [engine, keys.tolist(), position, gaussian, cached],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    engine, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((engine, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def epoch_batches(dataset, seed, epoch, batch_size, start_batch=0):
    # A dedicated generator makes resumed sample order independent of dropout RNG.
    generator = torch.Generator().manual_seed(seed + 1000003 * epoch)
    order = torch.randperm(len(dataset), generator=generator).tolist()
    remaining = order[start_batch * batch_size:]
    return DataLoader(Subset(dataset, remaining), batch_size=batch_size,
                      generator=torch.Generator().manual_seed(seed + epoch), num_workers=0)


@torch.no_grad()
def export_dev_predictions(model, dataset, rows, config, device, path):
    model.eval()
    temporary = path.with_suffix(".jsonl.tmp")
    offset = 0
    with temporary.open("w", encoding="utf-8") as stream:
        for cpu in DataLoader(dataset, batch_size=config["eval_batch_size"]):
            with autocast(config, device):
                output = model(cpu["input_ids"].to(device), cpu["attention_mask"].to(device))
            probabilities = output["main"].float().softmax(-1).cpu()
            for gold, probs in zip(cpu["main_labels"].tolist(), probabilities.tolist()):
                row = rows[offset]
                stream.write(json.dumps({"row_id": row["row_id"], "group_id": row["group_id"],
                    "gold": gold, "prediction": int(np.argmax(probs)), "probabilities": probs}) + "\n")
                offset += 1
    if offset != len(rows):
        raise ValueError("Prediction rows are not aligned with the development view")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description="Frozen full-data development run; never loads test")
    parser.add_argument("--config", default="configs/full_dev_v1.json")
    parser.add_argument("--variant", required=True, choices=["pac", "multitask", "target_attention"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = within(ROOT, ROOT / args.config)
    config = read_json(config_path)
    if config["test_evaluation_allowed"] or config["selection_metric"] != "primary_dev_macro_f1":
        raise ValueError("Only development Macro-F1 selection is permitted")
    if args.seed not in config["seeds"] or args.variant not in config["variants"]:
        raise ValueError("Run is outside the frozen configuration")
    if args.smoke:
        config.update({"train_limit": 24, "dev_limit": 12, "aux_dev_limit": 12,
                       "epochs": 1, "checkpoint_every_updates": 1, "progress_every_updates": 1,
                       "output_dir": config["smoke_output_dir"]})
    destination = within(ROOT, ROOT / config["output_dir"] / f"{args.variant}_seed{args.seed}")
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "result.json").exists():
        raise ValueError("Completed run exists; validate and skip using run_full.py")
    identity = {"config_sha256": sha256(config_path),
                "data_manifest_sha256": sha256(ROOT / config["data_dir"] / "manifest.json"),
                "code_sha256": code_hashes(), "variant": args.variant,
                "seed": args.seed, "smoke_only": args.smoke}
    def verify_identity():
        if (sha256(config_path) != identity["config_sha256"] or code_hashes() != identity["code_sha256"]
                or sha256(ROOT / config["data_dir"] / "manifest.json") != identity["data_manifest_sha256"]):
            raise ValueError("Frozen inputs changed during training")

    print(json.dumps({"phase": "verify_and_encode", "variant": args.variant, "seed": args.seed}), flush=True)
    views, fingerprints, data_sha = read_views(config)
    datasets, alignment = encode_views(views, fingerprints, config)
    if args.variant != "pac" and (not alignment["train"]["target_annotation_rows"]
                                  or not alignment["train"]["positive_span_tokens"]):
        raise ValueError("Usable target and span supervision are required")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.smoke and device.type != "cuda":
        raise RuntimeError("Full-data run requires the audited CUDA device")
    if device.type == "cuda" and torch.cuda.mem_get_info()[0] < config["min_free_gpu_gib"] * 1024**3:
        raise RuntimeError("Insufficient free GPU memory")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    model = JournalPAC(config, args.variant).to(device)
    encoder_parameters = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_parameters}
    heads = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW([{"params": encoder_parameters, "lr": config["encoder_lr"]},
                                  {"params": heads, "lr": config["head_lr"]}], weight_decay=config["weight_decay"])
    batches = math.ceil(len(datasets["train"]) / config["batch_size"])
    updates_per_epoch = math.ceil(batches / config["grad_accum"])
    total_updates = updates_per_epoch * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_updates * config["warmup_ratio"]), total_updates)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["mixed_precision"] == "fp16")
    counts = torch.bincount(datasets["train"].values["main_labels"], minlength=3).float()
    span_labels = datasets["train"].values["span_labels"]
    span_weight = min(config["span_positive_weight_cap"], float(span_labels.eq(0).sum()) / max(1, int(span_labels.eq(1).sum())))
    span_weights = torch.tensor([1.0, span_weight], device=device)
    environment = {name: importlib.metadata.version(name) for name in
                   ("torch", "transformers", "tokenizers", "pyvi", "scikit-learn", "numpy")}
    metadata = {**identity, "config": config, "subset_fingerprints": fingerprints, "alignment": alignment,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "span_positive_weight_train_only": span_weight, "environment": environment,
        "device": str(device), "test_loaded": False, "updates_per_epoch": updates_per_epoch}
    old_metadata = destination / "metadata.json"
    if old_metadata.exists():
        previous = read_json(old_metadata)
        if any(previous[key] != metadata[key] for key in identity) or previous["subset_fingerprints"] != fingerprints or previous["environment"] != environment:
            raise ValueError("Cannot resume a run with changed inputs or environment")
    write_json(old_metadata, metadata)
    first_epoch, start_batch, update, best, best_epoch = 1, 0, 0, -1.0, None
    losses, history, previous_elapsed, resume_count = [], [], 0.0, 0
    checkpoint = destination / "last_checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Resume checkpoint identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first_epoch, start_batch, update = state["epoch"], state["next_batch"], state["update"]
        best, best_epoch, history, losses = state["best"], state["best_epoch"], state["history"], state["losses"]
        previous_elapsed, resume_count = state["elapsed_seconds"], state["resume_count"] + 1
        restore_rng(state["rng"])
        del state
        write_json(destination / "history.json", history)
        print(json.dumps({"phase": "resumed", "epoch": first_epoch, "next_batch": start_batch, "update": update}), flush=True)
    started = time.monotonic()
    elapsed = lambda: round(previous_elapsed + time.monotonic() - started, 2)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def save_checkpoint(epoch, next_batch):
        verify_identity()
        atomic_save({"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng(),
            "epoch": epoch, "next_batch": next_batch, "update": update, "best": best,
            "best_epoch": best_epoch, "history": history, "losses": losses,
            "elapsed_seconds": elapsed(), "resume_count": resume_count}, checkpoint)

    for epoch in range(first_epoch, config["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        weights = None
        if epoch >= config["drw_start_epoch"]:
            beta = config["cb_beta"]
            weights = (1 - beta) / (1 - beta ** counts.clamp_min(1))
            weights = (weights / weights.mean()).to(device)
        for index, cpu in enumerate(epoch_batches(datasets["train"], args.seed, epoch, config["batch_size"], start_batch), start=start_batch):
            batch = {key: value.to(device) for key, value in cpu.items()}
            group_start = index // config["grad_accum"] * config["grad_accum"]
            accumulation_size = min(config["grad_accum"], batches - group_start)
            with autocast(config, device):
                first = model(batch["input_ids"], batch["attention_mask"])
                second = model(batch["input_ids"], batch["attention_mask"])
                loss = joint_loss(first, second, batch, config, weights, span_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            scaler.scale(loss / accumulation_size).backward()
            losses.append(float(loss.detach()))
            if (index + 1) % config["grad_accum"] == 0 or index + 1 == batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                progress = {"phase": "training", "epoch": epoch, "batch": index + 1, "batches_per_epoch": batches,
                    "update": update, "total_updates": total_updates, "elapsed_seconds": elapsed(),
                    "recent_mean_loss": float(np.mean(losses[-100:])), "test_loaded": False}
                if update % config["progress_every_updates"] == 0 or index + 1 == batches:
                    write_json(destination / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
                if update % config["checkpoint_every_updates"] == 0 or index + 1 == batches:
                    save_checkpoint(epoch, index + 1)
        metric = evaluate(model, datasets["dev"], config, device)
        history.append({"epoch": epoch, "mean_training_loss": float(np.mean(losses)), "primary_dev": metric,
                        "elapsed_seconds": elapsed(), "drw_active": weights is not None})
        if metric["macro_f1"] > best:
            best, best_epoch = metric["macro_f1"], epoch
            atomic_save(model.state_dict(), destination / "best_model.pt")
        losses, start_batch = [], 0
        write_json(destination / "history.json", history)
        save_checkpoint(epoch + 1, 0)
        print(json.dumps({"phase": "epoch_complete", "epoch": epoch, "dev_macro_f1": metric["macro_f1"],
                          "best_epoch": best_epoch, "elapsed_seconds": elapsed()}), flush=True)
    model.load_state_dict(torch.load(destination / "best_model.pt", map_location="cpu", weights_only=True))
    prediction_path = destination / "dev_predictions.jsonl"
    export_dev_predictions(model, datasets["dev"], views["dev"], config, device, prediction_path)
    result = {"variant": args.variant, "seed": args.seed, "best_epoch": best_epoch,
        "primary_dev": evaluate(model, datasets["dev"], config, device),
        "target_dev": evaluate(model, datasets["targets_dev"], config, device, "targets"),
        "span_dev": evaluate(model, datasets["spans_dev"], config, device, "spans"),
        "dev_predictions_sha256": sha256(prediction_path), "updates_completed": update,
        "elapsed_seconds": elapsed(), "resume_count": resume_count,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else None,
        "test_loaded": False, "smoke_only": args.smoke,
        "interpretation": "Compatibility smoke only" if args.smoke else "Full-data development comparison; not final test or independent-corpus generalization"}
    verify_identity()
    write_json(destination / "result.json", result)
    write_json(destination / "progress.json", {"phase": "complete", "test_loaded": False, "elapsed_seconds": elapsed()})
    print(json.dumps({"phase": "run_complete", "variant": args.variant, "seed": args.seed, "dev_macro_f1": result["primary_dev"]["macro_f1"]}), flush=True)


if __name__ == "__main__":
    main()
