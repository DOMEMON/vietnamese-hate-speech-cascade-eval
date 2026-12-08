"""Versioned matched linear/span trainer with checkpointed stop and resume."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import math
import sys
import random
import time

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup

from .linear_span import LinearSpan, joint_loss, load_data, validate_config
from .train import autocast, evaluate
from .train_full import CODE_FILES as FROZEN_CODE_FILES
from .train_full import atomic_save, capture_rng, epoch_batches, export_dev_predictions, restore_rng
from .vicorpreviews_metrics import export_native_span_predictions
from tools.audit_common import ROOT, read_json, sha256, within, write_json
from tools.run_aux_ablation import effective_config

CODE_FILES = (*FROZEN_CODE_FILES, "src/vicorpreviews_data.py", "src/vicorpreviews_metrics.py",
              "src/train_linear_span.py", "src/linear_span.py", "src/native_baselines.py",
              "tools/run_aux_ablation.py", "tools/prepare_vicorpreviews_v1.py",
              "tools/evaluate_native_aux_dev.py", "tools/audit_common.py")


def code_hashes():
    return {name: sha256(ROOT / name) for name in CODE_FILES}


def model_fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(f"{name}:{tuple(value.shape)}:{value.dtype}".encode())
        digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest().upper()


def main():
    parser = argparse.ArgumentParser(description="Native ViCorpReviews development training; no test view")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--variant", choices=["mean_span"], default="mean_span")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--recovery-smoke", action="store_true")
    parser.add_argument("--stop-after-one-update", action="store_true")
    args = parser.parse_args()
    if (args.recovery_smoke or args.stop_after_one_update) and not args.smoke:
        raise ValueError("Recovery probe flags are smoke-only")
    path = within(ROOT, ROOT / args.config)
    config = effective_config(read_json(path), args.smoke)
    validate_config(config)
    if args.seed not in config["seeds"] or config["selection_metric"] != "primary_dev_macro_f1":
        raise ValueError("Run outside the declared native development protocol")
    destination = within(ROOT, ROOT / config["output_dir"] / f"mean_span_seed{args.seed}")
    if args.recovery_smoke:
        destination = destination.with_name(destination.name + "_recovery")
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "result.json").exists():
        raise ValueError("Completed run exists; validate and skip through the suite runner")
    identity = {"config_sha256": sha256(path), "data_manifest_sha256": sha256(ROOT / config["data_dir"] / "manifest.json"),
                "native_bundle_sha256": config["native_bundle_sha256"], "code_sha256": code_hashes(),
                "variant": "mean_span", "seed": args.seed, "smoke_only": args.smoke, "recovery_smoke": args.recovery_smoke, "linear_span_arm": config["linear_span_arm"]}

    def verify_identity():
        if (sha256(path) != identity["config_sha256"] or code_hashes() != identity["code_sha256"]
                or sha256(ROOT / config["data_dir"] / "manifest.json") != identity["data_manifest_sha256"]
                or sha256(ROOT / config["native_bundle"]) != identity["native_bundle_sha256"]):
            raise ValueError("Native frozen inputs changed during training")

    views, fingerprints, datasets, alignment = load_data(config)
    if alignment["train"]["target_annotation_rows"] or (config["span_loss_weight"] > 0 and not alignment["train"]["positive_span_tokens"]):
        raise ValueError("Native target absence/span support contract violated")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Audited native smoke/full runs require CUDA")
    if torch.cuda.mem_get_info()[0] < config["min_free_gpu_gib"] * 1024**3:
        raise RuntimeError("Insufficient free GPU memory")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    model = LinearSpan(config).to(device)
    initial_hash = model_fingerprint(model)
    encoder_parameters = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_parameters}
    heads = [p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer = torch.optim.AdamW([{"params": encoder_parameters, "lr": config["encoder_lr"]},
                                  {"params": heads, "lr": config["head_lr"]}], weight_decay=config["weight_decay"])
    batches = math.ceil(len(datasets["train"]) / config["batch_size"])
    updates_per_epoch = math.ceil(batches / config["grad_accum"])
    total_updates = updates_per_epoch * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_updates * config["warmup_ratio"]), total_updates)
    scaler = torch.amp.GradScaler("cuda", enabled=config["mixed_precision"] == "fp16")
    counts = torch.bincount(datasets["train"].values["main_labels"], minlength=3).float()
    labels = datasets["train"].values["span_labels"]
    positive_weight = min(config["span_positive_weight_cap"], float(labels.eq(0).sum()) / max(1, int(labels.eq(1).sum())))
    span_weights = torch.tensor([1.0, positive_weight], device=device)
    environment = {name: importlib.metadata.version(name) for name in
                   ("torch", "transformers", "tokenizers", "pyvi", "scikit-learn", "numpy")}
    metadata = {**identity, "config": config, "subset_fingerprints": fingerprints, "alignment": alignment,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "initial_model_state_sha256": initial_hash, "span_positive_weight_train_only": positive_weight,
                "class_counts_train_only": counts.int().tolist(), "environment": environment, "device": str(device),
                "updates_per_epoch": updates_per_epoch, "test_loaded": False, "target_annotations_available": False,
                "initialization": "Original pinned PhoBERT-base; no ViHSD trained checkpoint"}
    metadata_path = destination / "metadata.json"
    if metadata_path.exists():
        previous = read_json(metadata_path)
        if any(previous[k] != metadata[k] for k in (*identity, "subset_fingerprints", "environment", "initial_model_state_sha256")):
            raise ValueError("Cannot resume changed native inputs/environment/initialization")
    write_json(metadata_path, metadata)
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
    started = time.monotonic()
    elapsed = lambda: round(previous_elapsed + time.monotonic() - started, 2)
    torch.cuda.reset_peak_memory_stats()

    def save_checkpoint(epoch, next_batch):
        verify_identity()
        atomic_save({"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng(),
                     "epoch": epoch, "next_batch": next_batch, "update": update, "best": best,
                     "best_epoch": best_epoch, "history": history, "losses": losses,
                     "elapsed_seconds": elapsed(), "resume_count": resume_count}, checkpoint)

    stop_marker = ROOT / "experiments/linear_span_v1/STOP_REQUESTED"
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
                raise FloatingPointError("Nonfinite native loss")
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
                if update % config["progress_every_updates"] == 0 or index + 1 == batches:
                    progress = {"phase": "training", "epoch": epoch, "batch": index + 1, "batches_per_epoch": batches,
                                "update": update, "total_updates": total_updates, "elapsed_seconds": elapsed(),
                                "recent_mean_loss": float(np.mean(losses[-100:])), "test_loaded": False}
                    write_json(destination / "progress.json", progress)
                    print(progress, flush=True)
                stopping = stop_marker.exists() or (args.stop_after_one_update and update == 1)
                if stopping or update % config["checkpoint_every_updates"] == 0 or index + 1 == batches:
                    save_checkpoint(epoch, index + 1)
                if stopping:
                    write_json(destination / "progress.json", {"phase": "paused", "epoch": epoch,
                               "update": update, "next_batch": index + 1, "test_loaded": False})
                    print({"phase": "checkpointed_stop", "update": update}, flush=True)
                    return 75
        score = evaluate(model, datasets["dev"], config, device)
        history.append({"epoch": epoch, "mean_training_loss": float(np.mean(losses)), "primary_dev": score,
                        "elapsed_seconds": elapsed(), "drw_active": weights is not None})
        if score["macro_f1"] > best:
            best, best_epoch = score["macro_f1"], epoch
            atomic_save(model.state_dict(), destination / "best_model.pt")
        losses, start_batch = [], 0
        write_json(destination / "history.json", history)
        save_checkpoint(epoch + 1, 0)
        print({"phase": "epoch_complete", "epoch": epoch, "dev_macro_f1": score["macro_f1"], "best_epoch": best_epoch}, flush=True)
    model.load_state_dict(torch.load(destination / "best_model.pt", map_location="cpu", weights_only=True))
    prediction_path = destination / "dev_predictions.jsonl"
    export_dev_predictions(model, datasets["dev"], views["dev"], config, device, prediction_path)
    span_report = export_native_span_predictions(model, datasets["dev"], views["dev"], config, device, destination / "span_dev_predictions.jsonl")
    primary = evaluate(model, datasets["dev"], config, device)
    cm = primary["confusion_matrix"]
    result = {"variant": "mean_span", "linear_span_arm": config["linear_span_arm"], "seed": args.seed, "best_epoch": best_epoch,
              "primary_dev": primary, "target_dev": {"status": "no_native_target_annotations"},
              "span_dev": evaluate(model, datasets["dev"], config, device, "spans"), "native_span_dev": span_report,
              "dev_predictions_sha256": sha256(prediction_path), "selected_model_sha256": sha256(destination / "best_model.pt"),
              "updates_completed": update, "elapsed_seconds": elapsed(), "resume_count": resume_count,
              "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
              "error_counts": {"off_to_clean": cm[1][0], "hate_to_clean": cm[2][0], "clean_to_harmful": sum(cm[0][1:])},
              "test_loaded": False, "smoke_only": args.smoke,
              "interpretation": "Compatibility smoke only" if args.smoke else "Native ViCorpReviews development adaptation; dev-selected checkpoints"}
    verify_identity()
    write_json(destination / "result.json", result)
    write_json(destination / "progress.json", {"phase": "complete", "test_loaded": False, "elapsed_seconds": elapsed()})
    print({"phase": "run_complete", "arm": config["linear_span_arm"], "seed": args.seed, "dev_macro_f1": primary["macro_f1"]}, flush=True)


if __name__ == "__main__":
    sys.exit(main())

