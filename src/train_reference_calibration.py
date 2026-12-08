"""Versioned native linear trainer: finite horizons, early stop and safe resume."""
from __future__ import annotations

import argparse
import math
import random
import sys
import time

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup

from src.model import joint_loss
from src.native_baselines import LinearBaseline
from src.reference_calibration import (MASTER, class_weights, code_hashes, environment,
    load_inputs, master_config, resolved, run_folder, stopping, verify_lock)
from src.train import autocast, evaluate
from src.train_full import atomic_save, capture_rng, epoch_batches, export_dev_predictions, restore_rng
from src.train_native_baselines import model_fingerprint
from tools.audit_common import ROOT, read_json, sha256, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["a0", "a1", "a2"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--recovery", action="store_true")
    p.add_argument("--stop-after-update", type=int)
    p.add_argument("--max-seconds", type=float, default=36000)
    a = p.parse_args()
    c = master_config()
    if (a.seed not in c["seeds"] or ((a.recovery or a.stop_after_update) and not a.smoke)
            or not 0 < a.max_seconds <= c["max_attempt_seconds"]):
        raise ValueError("Worker outside protocol")
    verify_lock(c)
    base = resolved(c, a.arm, a.smoke)
    folder = run_folder(c, a.arm, a.seed, a.smoke, a.recovery)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        raise ValueError("Completed run must be validated/skipped by supervisor")
    views, datasets = load_inputs(c, a.smoke)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < c["min_free_gpu_gib"] * 2**30:
        raise RuntimeError("Insufficient CUDA resources")
    device = torch.device("cuda")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    model = LinearBaseline(base).to(device)
    initial_hash = model_fingerprint(model)
    encoder_parameters = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_parameters}
    optimizer = torch.optim.AdamW([
        {"params": encoder_parameters, "lr": base["encoder_lr"]},
        {"params": [p for p in model.parameters() if id(p) not in encoder_ids], "lr": base["head_lr"]}
    ], weight_decay=base["weight_decay"])
    batches = math.ceil(len(datasets["train"]) / base["batch_size"])
    updates_per_epoch = math.ceil(batches / base["grad_accum"])
    total_updates = updates_per_epoch * base["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_updates * base["warmup_ratio"]), total_updates)
    scaler = torch.amp.GradScaler("cuda", enabled=base["mixed_precision"] == "fp16")
    counts = torch.bincount(datasets["train"].values["main_labels"], minlength=3).float()
    identity = {"master_sha256": sha256(MASTER), "lock_sha256": sha256(ROOT / c["output_dir"] / "suite_lock.json"),
                "code_sha256": code_hashes(), "arm": a.arm, "seed": a.seed,
                "smoke_only": a.smoke, "recovery": a.recovery, "test_loaded": False}
    metadata = {**identity, "config": base, "environment": environment(),
                "initial_model_sha256": initial_hash, "parameters": sum(p.numel() for p in model.parameters()),
                "initial_rng_sha256": rng_hash(), "class_counts_train_only": counts.int().tolist(),
                "rows": {k: len(v) for k, v in views.items()}, "updates_per_epoch": updates_per_epoch,
                "two_stochastic_forwards": True, "auxiliary_supervision_used": False}
    if (folder / "metadata.json").exists() and read_json(folder / "metadata.json") != metadata:
        raise ValueError("Resume initialization/config/environment changed")
    write_json(folder / "metadata.json", metadata)
    first_epoch, start_batch, update, best, best_epoch = 1, 0, 0, -1.0, None
    history, losses, previous_elapsed, resumes, previous_peak = [], [], 0., 0, 0.
    checkpoint = folder / "last_checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first_epoch, start_batch, update = state["epoch"], state["next_batch"], state["update"]
        history, losses, best, best_epoch = state["history"], state["losses"], state["best"], state["best_epoch"]
        previous_elapsed, resumes = state["elapsed_seconds"], state["resume_count"] + 1
        previous_peak = state["peak_cuda_allocated_gib"]
        restore_rng(state["rng"])
        del state
    started = time.monotonic()
    elapsed = lambda: previous_elapsed + time.monotonic() - started
    torch.cuda.reset_peak_memory_stats()
    peak = lambda: max(previous_peak, torch.cuda.max_memory_allocated() / 2**30)
    stop_marker = ROOT / c["output_dir"] / "STOP_REQUESTED"

    def save(epoch, next_batch):
        verify_lock(c, inputs=False)
        atomic_save({"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng(),
            "epoch": epoch, "next_batch": next_batch, "update": update, "best": best, "best_epoch": best_epoch,
            "history": history, "losses": losses, "elapsed_seconds": elapsed(), "resume_count": resumes,
            "peak_cuda_allocated_gib": peak()}, checkpoint)

    for epoch in range(first_epoch, base["epochs"] + 1):
        # History is checkpointed with the optimizer; restart cannot reset patience.
        if stopping(history, base["patience"]):
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        weights = class_weights(base, counts, epoch, device)
        for index, cpu in enumerate(epoch_batches(datasets["train"], a.seed, epoch, base["batch_size"], start_batch), start=start_batch):
            batch = {k: v.to(device) for k, v in cpu.items()}
            group_start = index // base["grad_accum"] * base["grad_accum"]
            group_size = min(base["grad_accum"], batches - group_start)
            with autocast(base, device):
                first = model(batch["input_ids"], batch["attention_mask"])
                second = model(batch["input_ids"], batch["attention_mask"])
                loss = joint_loss(first, second, batch, base, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            scaler.scale(loss / group_size).backward()
            losses.append(float(loss.detach()))
            if (index + 1) % base["grad_accum"] and index + 1 != batches:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update += 1
            pause = (stop_marker.exists() or time.monotonic() - started >= a.max_seconds
                     or (a.stop_after_update is not None and update == a.stop_after_update))
            if pause or update % c["checkpoint_every_updates"] == 0 or index + 1 == batches:
                save(epoch, index + 1)
            if pause or update % c["progress_every_updates"] == 0 or index + 1 == batches:
                progress = {"phase": "paused" if pause else "training", "arm": a.arm, "seed": a.seed,
                    "epoch": epoch, "batch": index + 1, "batches_per_epoch": batches, "update": update,
                    "max_updates": total_updates, "elapsed_seconds": elapsed(), "best_epoch": best_epoch,
                    "recent_mean_loss": float(np.mean(losses[-100:])), "test_loaded": False}
                write_json(folder / "progress.json", progress)
                print(progress, flush=True)
            if pause:
                return 75
        score = evaluate(model, datasets["dev"], base, device)
        history.append({"epoch": epoch, "mean_training_loss": float(np.mean(losses)), "primary_dev": score,
                        "elapsed_seconds": elapsed(), "drw_active": weights is not None,
                        "learning_rates_after_epoch": scheduler.get_last_lr()})
        if score["macro_f1"] > best:
            best, best_epoch = score["macro_f1"], epoch
            atomic_save(model.state_dict(), folder / f"selected_epoch{epoch}.pt")
        losses, start_batch = [], 0
        write_json(folder / "history.json", history)
        save(epoch + 1, 0)
        print({"phase": "epoch_complete", "epoch": epoch, "dev_macro_f1": score["macro_f1"],
               "best_epoch": best_epoch, "early_stop": stopping(history, base["patience"])}, flush=True)
    selected = folder / f"selected_epoch{best_epoch}.pt"
    model.load_state_dict(torch.load(selected, map_location="cpu", weights_only=True))
    predictions = folder / "dev_predictions.jsonl"
    export_dev_predictions(model, datasets["dev"], views["dev"], base, device, predictions)
    primary = evaluate(model, datasets["dev"], base, device)
    verify_lock(c)
    write_json(folder / "history.json", history)
    write_json(folder / "result.json", {**identity, "best_epoch": best_epoch, "primary_dev": primary,
        "epochs_completed": len(history), "updates_completed": update, "elapsed_seconds": elapsed(),
        "resume_count": resumes, "peak_cuda_allocated_gib": peak(),
        "stop_reason": "patience" if stopping(history, base["patience"]) else "epoch_limit",
        "selected_model_sha256": sha256(selected), "selected_model_state_sha256": model_fingerprint(model),
        "dev_predictions_sha256": sha256(predictions)})
    write_json(folder / "progress.json", {"phase": "complete", "arm": a.arm, "seed": a.seed, "test_loaded": False})
    print({"phase": "complete", "arm": a.arm, "seed": a.seed, "best_epoch": best_epoch}, flush=True)
    return 0


def rng_hash():
    import hashlib
    h = hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    for state in torch.cuda.get_rng_state_all():
        h.update(state.cpu().numpy().tobytes())
    return h.hexdigest().upper()


if __name__ == "__main__":
    sys.exit(main())
