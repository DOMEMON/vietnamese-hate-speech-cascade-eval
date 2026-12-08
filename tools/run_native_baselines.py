"""Locked six-run native baseline queue with prediction validation and recovery."""
from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from transformers import AutoConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.native_baselines import ARMS, load_data, validate_config
from src.train_native_baselines import code_hashes
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.prepare_content_controls import immutable_json
from tools.run_aux_ablation import effective_config, PACKAGES
from tools.run_native_span_weight import (aggregate, compare_results, other_workers,
    recover_budget, require_budget, resources, stop_worker, verify_hashes)
from tools.run_vicorpreviews_native import now

MASTER = ROOT / "configs/native_baselines_v1.json"
OWN = ("tools/run_native_baselines.py", "tools/start_native_baselines.ps1",
       "tests/test_native_baselines.py", "tools/run_native_span_weight.py",
       "tools/run_vicorpreviews_native.py", "tools/analyze_aux_ablation.py",
       "tools/prepare_content_controls.py")


def validate_master(master):
    expected = {k: {"model_name": v[0], "model_revision": v[1], "text_field": v[2]} for k, v in ARMS.items()}
    if (master["arms"] != expected or master["seeds"] != [42, 2024, 3407]
            or master["max_new_full_runs"] != 6 or master["max_worker_seconds"] != 108000
            or master["test_evaluation_allowed"]
            or master["output_dir"] != "experiments/native_baselines_v1"
            or master["smoke_output_dir"] != "experiments/native_baselines_smoke_v1"):
        raise ValueError("Locked baseline scope changed")


def configurations(master):
    validate_master(master)
    out = ROOT / master["output_dir"]
    paths = {arm: out / "resolved_configs" / f"{arm}.json" for arm in ARMS}
    configs = {arm: read_json(p) for arm, p in paths.items()}
    for arm, config in configs.items():
        validate_config(config)
        if (config["epochs"] != 5 or config["train_limit"] or config["dev_limit"]
                or config["baseline_arm"] != arm
                or config["output_dir"] != master["output_dir"] + "/" + arm
                or config["smoke_output_dir"] != master["smoke_output_dir"] + "/" + arm):
            raise ValueError("Full configuration changed")
    return configs, paths


def preflight(master):
    configs, paths = configurations(master)
    out = ROOT / master["output_dir"]
    old = read_json(ROOT / "experiments/native_span_weight_v1/suite_lock.json")
    hashes = dict(old["input_sha256"])
    preparation_path = out / "preparation.json"
    preparation = read_json(preparation_path)
    if preparation["test_loaded"] or preparation["test_labels_used"] or preparation["test_model_inference"]:
        raise ValueError("Preparation violated test lock")
    hashes.update(preparation["input_sha256"])
    files = [MASTER, ROOT / master["protocol"], preparation_path, *paths.values(),
             *[ROOT / p for p in (*code_hashes(), *OWN)]]
    environment = {name: importlib.metadata.version(name) for name in (*PACKAGES, "sentencepiece")}
    if any(environment[k] != v for k, v in old["expected"]["environment"].items()):
        raise ValueError("Frozen training package versions changed")
    free, audits = {}, {}
    for arm, config in configs.items():
        bundle_path = ROOT / config["baseline_bundle"]
        if sha256(bundle_path) != config["baseline_bundle_sha256"]:
            raise ValueError("Bundle changed since preparation")
        bundle = read_json(bundle_path)
        hashes.update(bundle["resources"])
        files.append(bundle_path)
        for entry in bundle["tensors"].values():
            path = ROOT / entry["path"]
            if sha256(path) != entry["sha256"]:
                raise ValueError("Prepared tensor changed")
            files.append(path)
        cfg = AutoConfig.from_pretrained(config["model_name"], revision=config["model_revision"], local_files_only=True)
        if cfg.max_position_embeddings - cfg.pad_token_id - 1 < config["max_length"]:
            raise ValueError("Encoder position capacity too small")
        free[arm] = resources(config)
        audits[arm] = {}
        for smoke in (False, True):
            views, fingerprints, datasets, audit = load_data(effective_config(config, smoke))
            if not all(torch.bincount(datasets["train"].values["main_labels"], minlength=3) > 0):
                raise ValueError("Subset lacks a class")
            if not smoke and ([len(views[k]) for k in ("train", "dev")] != [16913, 2120]
                              or fingerprints != old["expected"]["subset_fingerprints"]):
                raise ValueError("Native cohort differs from historical comparisons")
            audits[arm]["smoke" if smoke else "full"] = audit
    hashes.update({str(p): sha256(p) for p in files})
    verify_hashes(hashes)
    lock = {"master": master, "input_sha256": hashes, "code_sha256": code_hashes(),
            "environment": environment, "audits": audits, "test_loaded": False,
            "test_hygiene_only": True, "original_source_paths_unavailable": old["original_source_paths_unavailable"]}
    immutable_json(out / "suite_lock.json", lock)
    write_json(out / "readiness.json", {"lock_sha256": sha256(out / "suite_lock.json"),
               "resources": free, "test_loaded": False, "created_at": now()})
    print(json.dumps({"preflight": "passed", "resources": free}), flush=True)


def load_lock(master):
    configs, paths = configurations(master)
    out = ROOT / master["output_dir"]
    lock = read_json(out / "suite_lock.json")
    if (lock["master"] != master or lock["code_sha256"] != code_hashes() or lock["test_loaded"]
            or {p: importlib.metadata.version(p) for p in lock["environment"]} != lock["environment"]):
        raise ValueError("Locked runtime/scope changed")
    verify_hashes(lock["input_sha256"])
    return configs, paths, lock


def validate_probabilities(records):
    for row in records:
        p = np.asarray(row["probabilities"], dtype=float)
        if (p.shape != (3,) or not np.isfinite(p).all() or (p < 0).any()
                or abs(p.sum() - 1) > 1e-5 or int(p.argmax()) != row["prediction"]):
            raise ValueError("Invalid exported probabilities")


def validate_run(folder, path, config, seed, smoke, lock):
    meta, result = read_json(folder / "metadata.json"), read_json(folder / "result.json")
    effective = effective_config(config, smoke)
    views, fingerprints, _, _ = load_data(effective)
    expected = {"config_sha256": sha256(path), "code_sha256": lock["code_sha256"],
                "baseline_arm": config["baseline_arm"], "variant": "mean_linear", "seed": seed,
                "smoke_only": smoke, "test_loaded": False, "config": effective,
                "subset_fingerprints": fingerprints,
                "data_manifest_sha256": sha256(ROOT / config["data_dir"] / "manifest.json"),
                "baseline_bundle_sha256": config["baseline_bundle_sha256"]}
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Run metadata differs from locked baseline")
    if any(meta["environment"][k] != lock["environment"][k] for k in meta["environment"]):
        raise ValueError("Run environment mismatch")
    if (result["test_loaded"] or result["smoke_only"] != smoke or result["seed"] != seed
            or result["baseline_arm"] != config["baseline_arm"] or result["variant"] != "mean_linear"
            or meta["auxiliary_supervision_used"] or meta["target_annotations_available"]
            or result["updates_completed"] != meta["updates_per_epoch"] * effective["epochs"]):
        raise ValueError("Run incomplete or outside baseline scope")
    history = read_json(folder / "history.json")
    if [r["epoch"] for r in history] != list(range(1, effective["epochs"] + 1)):
        raise ValueError("Incomplete epoch history")
    best = max(history, key=lambda r: r["primary_dev"]["macro_f1"])
    if best["epoch"] != result["best_epoch"] or best["primary_dev"] != result["primary_dev"]:
        raise ValueError("Selected checkpoint does not reproduce the dev selection")
    for name, key in (("best_model.pt", "selected_model_sha256"), ("dev_predictions.jsonl", "dev_predictions_sha256")):
        if sha256(folder / name) != result[key]:
            raise ValueError("Selected model/prediction hash mismatch")
    records = [json.loads(line) for line in (folder / "dev_predictions.jsonl").read_text().splitlines()]
    validate_probabilities(records)
    predictions = align_predictions(records, views["dev"])
    score = metrics([r["main_label"] for r in views["dev"]], predictions)
    if score["confusion_matrix"] != result["primary_dev"]["confusion_matrix"] or abs(score["macro_f1"] - result["primary_dev"]["macro_f1"]) > 1e-12:
        raise ValueError("Recomputed prediction metrics differ")
    if smoke:
        checkpoint = torch.load(folder / "last_checkpoint.pt", map_location="cpu", weights_only=True)
        if (checkpoint["epoch"] != 2 or checkpoint["update"] != 2 or not checkpoint["rng"]["cuda"]
                or checkpoint["identity"]["config_sha256"] != sha256(path) or not checkpoint["optimizer"]["state"]):
            raise ValueError("Smoke recovery checkpoint incomplete")
    else:
        smoke_folder = ROOT / config["smoke_output_dir"] / "mean_linear_seed42"
        smoke_meta = read_json(smoke_folder / "metadata.json")
        if any(meta[k] != smoke_meta[k] for k in ("parameters", "trainable_parameters")):
            raise ValueError("Graph differs from smoke")
        if seed == 42 and meta["initial_model_state_sha256"] != smoke_meta["initial_model_state_sha256"]:
            raise ValueError("Full initialization differs from smoke")
    return result


def flat(result):
    p = result["primary_dev"]
    v = {k: p[k] for k in ("macro_f1", "accuracy")}
    for i, name in enumerate(("clean", "offensive", "hate")):
        v.update({f"{name}_{k}": p["per_class"][i][k] for k in ("precision", "recall", "f1")})
    v.update(result["error_counts"], elapsed_seconds=result["elapsed_seconds"], peak_cuda_allocated_gib=result["peak_cuda_allocated_gib"])
    v["clean_fpr"] = 1 - v["clean_recall"]
    return v


def summarize(master, dest, completed, smoke):
    runs = {}
    for arm, seed, result in completed:
        runs.setdefault(arm, {})[str(seed)] = flat(result)
    if not smoke:
        for arm in ("m0", "ms"):
            runs[arm] = {str(s): flat(read_json(ROOT / f"experiments/vicorpreviews_native_v1/{arm}/multitask_seed{s}/result.json")) for s in master["seeds"]}
    data = {"complete": len(completed) == (2 if smoke else 6), "completed_runs": len(completed),
            "total_runs": 2 if smoke else 6, "smoke_only": smoke, "test_loaded": False,
            "lock_sha256": sha256(ROOT / master["output_dir"] / "suite_lock.json"),
            "summary": {a: aggregate(r) for a, r in runs.items()}, "updated_at": now()}
    if not smoke:
        data["paired_baseline_minus_m0"] = {a: compare_results(runs.get(a, {}), runs["m0"], master["seeds"]) for a in ARMS}
        data["interpretation"] = "Exploratory dev; generic candidate screen is descriptive, not a baseline pass/fail requirement"
    write_json(dest / "suite_summary.json", data)
    lines = ["# Native Baselines V1", "", f"Validated new runs: {len(completed)}/{data['total_runs']}.",
             "Smoke only." if smoke else "Dev-selected classification baselines. No test evaluation.", "",
             "| Model | Seeds | Macro-F1 mean | Sample SD | OFF recall | HATE recall |",
             "|---|---|---:|---:|---:|---:|"]
    for arm, values in data["summary"].items():
        m = values["macro_f1"]
        sd = f"{m['sample_sd']:.4f}" if m["sample_sd"] is not None else "NA"
        lines.append(f"| {arm} | {','.join(m['by_seed'])} | {m['mean']:.4f} | {sd} | {values['offensive_recall']['mean']:.4f} | {values['hate_recall']['mean']:.4f} |")
    lines.extend(["", "M0/MS are reused historical references; MS has additional span supervision.",
                  "Compare complete paired seed sets, not partial means. Tokenizer coverage differs."])
    (dest / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def queue(master, smoke):
    if other_workers():
        raise RuntimeError("Another journal training/diagnostic worker is active")
    configs, paths, lock = load_lock(master)
    out = ROOT / master["output_dir"]
    lock_hash = sha256(out / "suite_lock.json")
    if read_json(out / "readiness.json")["lock_sha256"] != lock_hash:
        raise ValueError("Matching readiness required")
    if not smoke:
        sm = read_json(ROOT / master["smoke_output_dir"] / "suite_summary.json")
        if not sm["complete"] or not sm["smoke_only"] or sm["test_loaded"] or sm["lock_sha256"] != lock_hash:
            raise ValueError("Both real-model smoke runs must pass")
    guard = out / "active_queue.lock"
    if guard.exists():
        if psutil.pid_exists(read_json(guard)["pid"]):
            raise RuntimeError("Baseline supervisor already active")
        guard.unlink()
    with guard.open("x") as stream:
        json.dump({"pid": os.getpid()}, stream)
    dest = ROOT / master["smoke_output_dir" if smoke else "output_dir"]
    dest.mkdir(parents=True, exist_ok=True)
    ledger_path = out / "budget_ledger.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"charged_seconds": 0.0, "attempts": [], "active": None, "full_slots_started": []}
    recover_budget(ledger, time.time())
    write_json(ledger_path, ledger)
    completed, child, awake = [], None, False
    state = {"state": "starting", "pid": os.getpid(), "completed_runs": 0,
             "total_runs": 2 if smoke else 6, "smoke_only": smoke, "test_loaded": False}

    def update(**fields):
        state.update(fields, updated_at=now(), preventing_system_sleep=awake)
        write_json(dest / "queue_state.json", state)

    try:
        if os.name == "nt":
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Could not prevent sleep")
        summarize(master, dest, completed, smoke)
        for seed in ([42] if smoke else master["seeds"]):
            for arm, config in configs.items():
                update(state="validating_inputs", current={"arm": arm, "seed": seed}, child_pid=None)
                load_lock(master)
                if (out / "STOP_REQUESTED").exists():
                    raise RuntimeError("STOP_REQUESTED")
                folder = dest / arm / f"mean_linear_seed{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                if not (folder / "result.json").exists():
                    resources(config)
                    require_budget(ledger, master["max_worker_seconds"])
                    slot = f"{arm}:{seed}"
                    if not smoke and slot not in ledger["full_slots_started"]:
                        if len(ledger["full_slots_started"]) >= 6:
                            raise RuntimeError("Full-run slots exhausted")
                        ledger["full_slots_started"].append(slot)
                    cmd = [sys.executable, "-u", "-m", "src.train_native_baselines", "--config", str(paths[arm]), "--seed", str(seed)]
                    if smoke:
                        cmd.append("--smoke")
                    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
                    start = time.monotonic()
                    ledger["active"] = {"arm": arm, "seed": seed, "smoke": smoke, "started_unix": time.time(), "seconds": 0.0}
                    write_json(ledger_path, ledger)
                    with (folder / "console.log").open("a", encoding="utf-8") as log:
                        child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                        update(state="running", child_pid=child.pid)
                        while child.poll() is None:
                            elapsed = time.monotonic() - start
                            ledger["active"]["seconds"] = elapsed
                            write_json(ledger_path, ledger)
                            update(worker_seconds=elapsed, charged_worker_seconds=ledger["charged_seconds"] + elapsed)
                            if (out / "STOP_REQUESTED").exists() or ledger["charged_seconds"] + elapsed >= master["max_worker_seconds"]:
                                raise RuntimeError("Stop request or worker-time budget reached")
                            time.sleep(5)
                        code = child.returncode
                        child = None
                    elapsed = time.monotonic() - start
                    ledger["attempts"].append(dict(ledger["active"], seconds=elapsed, returncode=code, state="exited"))
                    ledger["charged_seconds"] += elapsed
                    ledger["active"] = None
                    write_json(ledger_path, ledger)
                    if code:
                        raise RuntimeError(f"Worker failed: {slot}; see console.log")
                update(state="validating_run", child_pid=None)
                result = validate_run(folder, paths[arm], config, seed, smoke, lock)
                load_lock(master)
                completed.append((arm, seed, result))
                summarize(master, dest, completed, smoke)
                update(completed_runs=len(completed))
        update(state="complete", current=None)
    except BaseException as error:
        if child is not None and child.poll() is None:
            stop_worker(child)
        if ledger.get("active"):
            elapsed = max(ledger["active"]["seconds"], time.time() - ledger["active"]["started_unix"])
            ledger["attempts"].append(dict(ledger["active"], seconds=elapsed, state="failed", error=str(error)))
            ledger["charged_seconds"] += elapsed
            ledger["active"] = None
            write_json(ledger_path, ledger)
        update(state="failed", error=str(error), child_pid=None)
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            awake = False
        update()
        guard.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--preflight", action="store_true")
    phases.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    master = read_json(MASTER)
    preflight(master) if args.preflight else queue(master, args.smoke)


if __name__ == "__main__":
    main()
