"""Resumable, eval-only teacher logits on the eligible TRAIN clone."""
from __future__ import annotations

import argparse
import shutil
import sys
import time

import torch

from src.distillation import (TEACHERS, build_model, cache_folder, cache_identity,
    configure_runtime, master_config, parent_config, parent_resolved, runtime_manifest,
    train_inputs, validate_cache, verify_lock)
from src.train import autocast
from src.train_full import atomic_save
from tools.audit_common import ROOT, sha256, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=TEACHERS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-seconds", type=float, required=True)
    a = p.parse_args()
    c = master_config()
    if not 0 < a.max_seconds <= c["max_attempt_seconds"]:
        raise ValueError("Cache attempt outside budget")
    started = time.monotonic()
    lock = verify_lock(c)
    identity = cache_identity(c, a.arm, a.seed, a.smoke)
    folder = cache_folder(c, a.arm, a.seed, a.smoke)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "receipt.json").exists():
        validate_cache(c, a.arm, a.seed, a.smoke)
        print("Existing teacher cache verified, not rewritten", flush=True)
        return 0
    rows, dataset = train_inputs(c, a.arm, a.smoke)
    base = parent_resolved(parent_config(), a.arm)
    configure_runtime(a.seed)
    model = build_model(base, a.arm, a.seed)
    teacher = lock["teachers"][str(a.seed)][a.arm]
    model.load_state_dict(torch.load(ROOT / teacher["path"], map_location="cpu", weights_only=True))
    device = torch.device("cuda")
    model.to(device).eval().requires_grad_(False)
    runtime = runtime_manifest(model)
    if runtime != teacher["runtime"]:
        raise ValueError("Teacher inference runtime differs from locked benchmark")
    torch.cuda.reset_peak_memory_stats()
    cursor, previous_elapsed, resumes = 0, 0., 0
    logits = torch.zeros(len(rows), 3, dtype=torch.float32)
    partial = folder / "partial_logits.pt"
    if partial.exists():
        state = torch.load(partial, map_location="cpu", weights_only=True)
        if (state["identity"] != identity or state["rows"] != rows
                or state["logits"].shape != logits.shape or not 0 <= state["cursor"] <= len(rows)):
            raise ValueError("Partial teacher cache identity differs")
        logits, cursor = state["logits"], state["cursor"]
        previous_elapsed, resumes = state["elapsed_seconds"], state["resume_count"] + 1
    batch_size = base["eval_batch_size"]
    stop = ROOT / c["output_dir"] / "STOP_REQUESTED"
    elapsed = lambda: previous_elapsed + time.monotonic() - started

    def save():
        if shutil.disk_usage(ROOT).free < c["min_free_disk_gib"] * 2**30:
            raise RuntimeError("Disk reserve breached before teacher-cache checkpoint")
        atomic_save({"identity": identity, "rows": rows, "logits": logits,
            "cursor": cursor, "elapsed_seconds": elapsed(), "resume_count": resumes}, partial)

    with torch.no_grad():
        for start in range(cursor, len(rows), batch_size):
            end = min(start + batch_size, len(rows))
            with autocast(base, device):
                output = model(dataset.values["input_ids"][start:end].to(device),
                               dataset.values["attention_mask"][start:end].to(device))
            value = output["main"].float().cpu()
            if not torch.isfinite(value).all():
                raise FloatingPointError("Nonfinite teacher output")
            logits[start:end] = value
            cursor = end
            pause = stop.exists() or time.monotonic() - started >= a.max_seconds
            if pause or (start // batch_size + 1) % c["cache_checkpoint_every_batches"] == 0 or end == len(rows):
                save()
                progress = {"phase": "paused" if pause else "teacher_cache", "arm": a.arm,
                    "seed": a.seed, "rows_done": cursor, "total_rows": len(rows),
                    "elapsed_seconds": elapsed(), "split": "train", "test_loaded": False}
                write_json(folder / "progress.json", progress)
                print(progress, flush=True)
            if pause:
                return 75
    verify_lock(c)
    path = folder / "train_logits.pt"
    atomic_save({"identity": identity, "rows": rows, "logits": logits}, path)
    write_json(folder / "receipt.json", {"identity": identity, "sha256": sha256(path),
        "rows": len(rows), "elapsed_seconds": elapsed(), "resume_count": resumes,
        "runtime": runtime, "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
        "teacher_training_in_sample": True, "dev_used_for_teacher_checkpoint_selection": True,
        "dev_or_test_forward_in_this_job": False})
    validate_cache(c, a.arm, a.seed, a.smoke)
    write_json(folder / "progress.json", {"phase": "complete", "arm": a.arm, "seed": a.seed,
        "rows_done": cursor, "total_rows": len(rows), "split": "train", "test_loaded": False})
    return 0


if __name__ == "__main__":
    sys.exit(main())
