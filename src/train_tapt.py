"""Bounded, resumable MLM adaptation and paired native classifier training."""
from __future__ import annotations

import argparse
import importlib.metadata
import math
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, get_linear_schedule_with_warmup

from src.model import joint_loss
from src.native_baselines import LinearBaseline
from src.tapt import MASTER, code_hashes, load_inputs, mask_tokens, row_fingerprint, transfer_encoder, validate_master
from src.train import autocast, evaluate
from src.train_full import atomic_save, capture_rng, epoch_batches, export_dev_predictions, restore_rng
from src.train_native_baselines import model_fingerprint
from tools.audit_common import ROOT, read_json, sha256, within, write_json


def run_folder(config, stage, arm, seed, smoke=False, recovery=False):
    root = ROOT / config["smoke_output_dir" if smoke else "output_dir"]
    suffix = "_recovery" if recovery else ""
    return within(root, root / f"{stage}_{arm}_seed{seed}{suffix}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["mlm", "classifier"], required=True)
    parser.add_argument("--arm", choices=["control", "tapt"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--stop-after-update", type=int)
    parser.add_argument("--max-seconds", type=float, default=172800)
    args = parser.parse_args()
    config = read_json(MASTER)
    validate_master(config)
    if (args.seed not in config["seeds"] or (args.stage == "mlm" and args.arm != "tapt")
            or ((args.recovery or args.stop_after_update) and not args.smoke)):
        raise ValueError("Run outside the declared TAPT protocol")
    base_path = ROOT / config["reference_config"]
    base = read_json(base_path)
    base["epochs"] = 1 if args.smoke else (config["mlm_epochs"] if args.stage == "mlm" else 5)
    folder = run_folder(config, args.stage, args.arm, args.seed, args.smoke, args.recovery)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        raise ValueError("Completed run exists; the queue must validate and skip it")
    datasets, views, bundle = load_inputs(config, args.stage, args.smoke)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < config["min_free_gpu_gib"] * 2**30:
        raise RuntimeError("Insufficient CUDA resources")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    identity = {"config_sha256": sha256(MASTER), "base_config_sha256": sha256(base_path),
                "bundle_sha256": sha256(ROOT / config["data_dir"] / "bundle.json"),
                "code_sha256": code_hashes(), "stage": args.stage, "arm": args.arm, "seed": args.seed,
                "smoke_only": args.smoke, "recovery": args.recovery}
    transfer_missing, head_hash, original_encoder_hash = [], None, None
    if args.stage == "mlm":
        model, info = AutoModelForMaskedLM.from_pretrained(base["model_name"], revision=base["model_revision"],
                            local_files_only=True, use_safetensors=False, output_loading_info=True)
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise ValueError(f"Original pretrained MLM weights missing: {info}")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        parameters = [{"params": model.parameters(), "lr": config["mlm_lr"]}]
    else:
        model = LinearBaseline(base)
        head_hash = model_fingerprint(model.classifier)
        original_encoder_hash = model_fingerprint(model.encoder)
        if args.arm == "tapt":
            mlm_folder = run_folder(config, "mlm", "tapt", args.seed, args.smoke)
            receipt = read_json(mlm_folder / "result.json")
            path = mlm_folder / "final_encoder.pt"
            if (receipt["test_loaded"] or receipt["stage"] != "mlm" or receipt["seed"] != args.seed
                    or receipt["smoke_only"] != args.smoke or sha256(path) != receipt["encoder_sha256"]
                    or receipt["bundle_sha256"] != identity["bundle_sha256"]
                    or receipt["code_sha256"] != identity["code_sha256"]):
                raise ValueError("Adapted encoder receipt mismatch")
            identity["adapted_encoder_sha256"] = receipt["encoder_sha256"]
            transfer_missing = transfer_encoder(model.encoder, torch.load(path, map_location="cpu", weights_only=True))
        encoder_parameters = list(model.encoder.parameters())
        encoder_ids = {id(p) for p in encoder_parameters}
        parameters = [{"params": encoder_parameters, "lr": base["encoder_lr"]},
                      {"params": [p for p in model.parameters() if id(p) not in encoder_ids], "lr": base["head_lr"]}]
    model.to(device)
    initial_hash = model_fingerprint(model)
    optimizer = torch.optim.AdamW(parameters, weight_decay=base["weight_decay"])
    batches = math.ceil(len(datasets["train"]) / base["batch_size"])
    updates_per_epoch = math.ceil(batches / base["grad_accum"])
    total_updates = updates_per_epoch * base["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_updates * base["warmup_ratio"]), total_updates)
    scaler = torch.amp.GradScaler("cuda", enabled=base["mixed_precision"] == "fp16")
    counts = None if args.stage == "mlm" else torch.bincount(datasets["train"].values["main_labels"], minlength=3).float()
    metadata = {**identity, "initial_model_sha256": initial_hash, "original_encoder_sha256": original_encoder_hash,
                "initial_head_sha256": head_hash, "transfer_missing_unused_pooler": transfer_missing,
                "initial_rng_sha256": sha256_rng(), "parameters": sum(p.numel() for p in model.parameters()),
                "row_fingerprints": {k: row_fingerprint(v) for k, v in views.items()},
                "class_counts_train_only": None if counts is None else counts.int().tolist(),
                "epochs": base["epochs"], "updates_per_epoch": updates_per_epoch,
                "environment": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "numpy", "tokenizers")},
                "test_loaded": False, "mlm_uses_class_labels": False}
    if (folder / "metadata.json").exists() and read_json(folder / "metadata.json") != metadata:
        raise ValueError("Resume initialization or environment differs")
    write_json(folder / "metadata.json", metadata)
    epoch_start, start_batch, update = 1, 0, 0
    history, losses, best, best_epoch = [], [], -1.0, None
    previous_elapsed, resumes, masked_tokens = 0.0, 0, 0
    checkpoint = folder / "last_checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        epoch_start, start_batch, update = state["epoch"], state["next_batch"], state["update"]
        history, losses, best, best_epoch = state["history"], state["losses"], state["best"], state["best_epoch"]
        previous_elapsed, resumes, masked_tokens = state["elapsed_seconds"], state["resume_count"] + 1, state["masked_tokens"]
        restore_rng(state["rng"])
        del state
    started = time.monotonic()
    elapsed = lambda: previous_elapsed + time.monotonic() - started
    stop_marker = ROOT / config["output_dir"] / "STOP_REQUESTED"
    torch.cuda.reset_peak_memory_stats()

    def verify():
        if (code_hashes() != identity["code_sha256"] or sha256(MASTER) != identity["config_sha256"]
                or sha256(ROOT / config["data_dir"] / "bundle.json") != identity["bundle_sha256"]):
            raise ValueError("Frozen inputs/code changed during training")

    def save(epoch, next_batch):
        verify()
        atomic_save({"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng(),
                     "epoch": epoch, "next_batch": next_batch, "update": update, "history": history,
                     "losses": losses, "best": best, "best_epoch": best_epoch, "masked_tokens": masked_tokens,
                     "elapsed_seconds": elapsed(), "resume_count": resumes}, checkpoint)

    for epoch in range(epoch_start, base["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        weights = None
        if counts is not None and epoch >= base["drw_start_epoch"]:
            weights = (1 - base["cb_beta"]) / (1 - base["cb_beta"] ** counts.clamp_min(1))
            weights = (weights / weights.mean()).to(device)
        for index, cpu in enumerate(epoch_batches(datasets["train"], args.seed, epoch, base["batch_size"], start_batch), start=start_batch):
            group_start = index // base["grad_accum"] * base["grad_accum"]
            group_size = min(base["grad_accum"], batches - group_start)
            with autocast(base, device):
                if args.stage == "mlm":
                    row_ids = [views["train"][i]["row_id"] for i in cpu["row_index"].tolist()]
                    tokens, labels = mask_tokens(cpu["input_ids"], cpu["attention_mask"], row_ids, args.seed, epoch,
                        bundle["vocab_size"], bundle["special_ids"], bundle["mask_id"], config["mlm_probability"])
                    masked_tokens += int(labels.ne(-100).sum())
                    loss = model(input_ids=tokens.to(device), attention_mask=cpu["attention_mask"].to(device), labels=labels.to(device)).loss
                else:
                    batch = {k: v.to(device) for k, v in cpu.items()}
                    first = model(batch["input_ids"], batch["attention_mask"])
                    second = model(batch["input_ids"], batch["attention_mask"])
                    loss = joint_loss(first, second, batch, base, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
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
            stopping = (stop_marker.exists() or time.monotonic() - started >= args.max_seconds
                        or (args.stop_after_update is not None and update == args.stop_after_update))
            if stopping or update % config["checkpoint_every_updates"] == 0 or index + 1 == batches:
                save(epoch, index + 1)
            if stopping or update % config["progress_every_updates"] == 0 or index + 1 == batches:
                progress = {"phase": "paused" if stopping else "training", "stage": args.stage, "arm": args.arm,
                    "epoch": epoch, "batch": index + 1, "batches_per_epoch": batches, "update": update,
                    "total_updates": total_updates, "elapsed_seconds": elapsed(),
                    "recent_mean_loss": float(np.mean(losses[-100:])), "masked_tokens": masked_tokens, "test_loaded": False}
                write_json(folder / "progress.json", progress)
                print(progress, flush=True)
            if stopping:
                return 75
        record = {"epoch": epoch, "mean_training_loss": float(np.mean(losses)), "elapsed_seconds": elapsed()}
        if args.stage == "classifier":
            score = evaluate(model, datasets["dev"], base, device)
            record["primary_dev"] = score
            record["drw_active"] = weights is not None
            if score["macro_f1"] > best:
                best, best_epoch = score["macro_f1"], epoch
                atomic_save(model.state_dict(), folder / f"selected_epoch{epoch}.pt")
        history.append(record)
        losses, start_batch = [], 0
        write_json(folder / "history.json", history)
        save(epoch + 1, 0)
        print({"phase": "epoch_complete", **record}, flush=True)
    result = {**identity, "updates_completed": update, "epochs_completed": len(history),
              "elapsed_seconds": elapsed(), "resume_count": resumes, "masked_tokens": masked_tokens,
              "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30, "test_loaded": False}
    if args.stage == "mlm":
        path = folder / "final_encoder.pt"
        atomic_save(model.base_model.state_dict(), path)
        result.update(encoder_sha256=sha256(path), selection="fixed_final_mlm_epoch_no_dev",
                      mlm_reads=["mlm_train"], class_labels_used=False)
    else:
        selected = folder / f"selected_epoch{best_epoch}.pt"
        model.load_state_dict(torch.load(selected, map_location="cpu", weights_only=True))
        path = folder / "dev_predictions.jsonl"
        export_dev_predictions(model, datasets["dev"], views["dev"], base, device, path)
        result.update(best_epoch=best_epoch, primary_dev=evaluate(model, datasets["dev"], base, device),
                      dev_predictions_sha256=sha256(path), selected_model_sha256=sha256(selected))
    verify()
    write_json(folder / "result.json", result)
    write_json(folder / "progress.json", {"phase": "complete", "stage": args.stage, "test_loaded": False})
    print({"phase": "complete", "stage": args.stage, "arm": args.arm, "seed": args.seed}, flush=True)
    return 0


def sha256_rng():
    import hashlib
    digest = hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    for state in torch.cuda.get_rng_state_all():
        digest.update(state.cpu().numpy().tobytes())
    return digest.hexdigest().upper()


if __name__ == "__main__":
    sys.exit(main())
