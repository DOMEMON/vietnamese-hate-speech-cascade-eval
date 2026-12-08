"""Prepare, validate, smoke, and supervise the finite train-only TAPT queue."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer

from src.native_baselines import load_data
from src.tapt import MASTER, code_hashes, load_inputs, mask_tokens, validate_master
from src.train_full import atomic_save
from src.train_tapt import run_folder
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.audit_common import ROOT, read_json, sha256, within, write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def offline_env():
    return dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
                HF_HUB_DISABLE_PROGRESS_BARS="1")


def resources(config):
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < config["min_free_disk_gib"] or psutil.virtual_memory().available < 3 * 2**30:
        raise RuntimeError("Insufficient disk or RAM for declared TAPT budget")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < config["min_free_gpu_gib"] * 2**30:
        raise RuntimeError("Insufficient free CUDA memory")
    return {"disk_free_gib": free, "cuda_free_gib": torch.cuda.mem_get_info()[0] / 2**30,
            "gpu": torch.cuda.get_device_name()}


def write_mlm_manifest(config):
    folder = ROOT / config["data_dir"]
    bundle = read_json(folder / "bundle.json")
    payload = {key: bundle[key] for key in ("test_loaded", "special_ids", "mask_id", "vocab_size", "model_revision")}
    payload["splits"] = {"mlm_train": bundle["splits"]["mlm_train"]}
    path = folder / "mlm_bundle.json"
    if path.exists() and read_json(path) != payload:
        raise ValueError("Separate MLM manifest changed")
    write_json(path, payload)
    return path


def prepare(config):
    validate_master(config)
    out = ROOT / config["output_dir"]
    if (out / "suite_lock.json").exists():
        lock = read_json(out / "suite_lock.json")
        if lock["code_sha256"] != code_hashes():
            # Preflight-only corrections are allowed before the first smoke metadata.
            roots = [out, ROOT / config["smoke_output_dir"]]
            if any(root.exists() and any(root.rglob("metadata.json")) for root in roots):
                raise ValueError("Cannot relock after any training/smoke has started")
            if lock["master"] != config:
                raise ValueError("Declared protocol changed; create a new experiment")
            for path, expected in lock["input_sha256"].items():
                if sha256(Path(path)) != expected:
                    raise ValueError("Prepared source changed before final preflight")
            mlm_path = write_mlm_manifest(config)
            write_json(out / "preflight_initial_lock.json", lock)
            lock["code_sha256"] = code_hashes()
            lock["input_sha256"][str(mlm_path)] = sha256(mlm_path)
            write_json(out / "suite_lock.json", lock)
        verify_lock(config)
        print("Existing TAPT preparation verified; not modifying cloned data", flush=True)
        return
    resources(config)
    base_path = ROOT / config["reference_config"]
    base = read_json(base_path)
    views, fingerprints, datasets, _ = load_data(base)
    if [len(views[k]) for k in ("train", "dev")] != [16913, 2120]:
        raise ValueError("Unexpected native cohort")
    tokenizer = AutoTokenizer.from_pretrained(base["model_name"], revision=base["model_revision"], local_files_only=True)
    data_dir = within(ROOT / "data/processed/tapt_v1", ROOT / config["data_dir"])
    if data_dir.exists():
        raise FileExistsError("Incomplete preparation exists; inspect rather than overwrite")
    source_bundle_path = ROOT / base["baseline_bundle"]
    source_bundle = read_json(source_bundle_path)
    native_manifest_path = ROOT / base["data_dir"] / "manifest.json"
    native_manifest = read_json(native_manifest_path)
    source_paths = [base_path, source_bundle_path, native_manifest_path,
                    *[ROOT / e["path"] for e in source_bundle["tensors"].values()],
                    *[ROOT / e["path"] for e in native_manifest["files"].values()]]
    weights = try_to_load_from_cache(base["model_name"], "pytorch_model.bin", revision=base["model_revision"])
    if not isinstance(weights, str):
        raise FileNotFoundError("Original pinned MLM weights unavailable locally")
    for name in ("pytorch_model.bin", "config.json", "vocab.txt", "bpe.codes"):
        cached = try_to_load_from_cache(base["model_name"], name, revision=base["model_revision"])
        if not isinstance(cached, str):
            raise FileNotFoundError(f"Missing pinned cache resource: {name}")
        source_paths.append(Path(cached))
    source_hashes = {str(p): sha256(p) for p in source_paths}
    train_groups = {r["group_id"] for r in views["train"]}
    if train_groups & {r["group_id"] for r in views["dev"]}:
        raise ValueError("TRAIN/DEV connected group leakage")
    token_hashes = {}
    for split in ("train", "dev"):
        token_hashes[split] = {hashlib.sha256(r.numpy().tobytes()).hexdigest()
                               for r in datasets[split].values["input_ids"]}
    if token_hashes["train"] & token_hashes["dev"]:
        raise ValueError("TRAIN/DEV identical model input leakage")
    data_dir.mkdir(parents=True)
    splits = {}
    for split in ("train", "dev"):
        path = data_dir / f"{split}.pt"
        atomic_save(datasets[split].values, path)
        cloned = torch.load(path, weights_only=True, map_location="cpu")
        if any(not torch.equal(cloned[k], v) for k, v in datasets[split].values.items()):
            raise ValueError("Clone differs from frozen selected tensors")
        rows = [{k: r[k] for k in ("row_id", "group_id", "main_label")} for r in views[split]]
        splits[split] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "rows": rows}
    mlm = {k: datasets["train"].values[k].clone() for k in ("input_ids", "attention_mask")}
    path = data_dir / "mlm_train.pt"
    atomic_save(mlm, path)
    splits["mlm_train"] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                            "rows": [{"row_id": r["row_id"]} for r in views["train"]]}
    # Check every training example has a maskable text token before any GPU job.
    mask_tokens(mlm["input_ids"], mlm["attention_mask"], [r["row_id"] for r in views["train"]],
                42, 1, len(tokenizer), tokenizer.all_special_ids, tokenizer.mask_token_id)
    write_json(data_dir / "bundle.json", {"splits": splits, "test_loaded": False,
        "source_hashes": source_hashes, "native_fingerprints": fingerprints,
        "special_ids": tokenizer.all_special_ids, "mask_id": tokenizer.mask_token_id,
        "vocab_size": len(tokenizer), "model_revision": base["model_revision"],
        "guard": {"train_dev_group_overlap": 0, "train_dev_model_input_overlap": 0,
                  "test_reopened": False, "historical_guard_manifest_sha256": sha256(native_manifest_path)}})
    mlm_manifest_path = write_mlm_manifest(config)
    if any(sha256(Path(p)) != h for p, h in source_hashes.items()):
        raise ValueError("Original inputs changed during cloning")
    inputs = dict(source_hashes)
    inputs.update({str(ROOT / config["data_dir"] / "bundle.json"): sha256(data_dir / "bundle.json")})
    inputs[str(mlm_manifest_path)] = sha256(mlm_manifest_path)
    inputs.update({str(ROOT / e["path"]): e["sha256"] for e in splits.values()})
    lock = {"master": config, "code_sha256": code_hashes(), "input_sha256": inputs,
            "environment": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "numpy", "tokenizers")},
            "created_at": now(), "test_loaded": False, "resources_at_preparation": resources(config)}
    write_json(out / "suite_lock.json", lock)
    verify_lock(config)
    print(json.dumps({"preparation": "passed", "rows": [16913, 2120], "test_loaded": False}), flush=True)


def verify_lock(config):
    validate_master(config)
    lock = read_json(ROOT / config["output_dir"] / "suite_lock.json")
    if lock["master"] != config or lock["code_sha256"] != code_hashes() or lock["test_loaded"]:
        raise ValueError("TAPT scope/code lock mismatch")
    if {k: importlib.metadata.version(k) for k in lock["environment"]} != lock["environment"]:
        raise ValueError("TAPT runtime changed")
    for path, expected in lock["input_sha256"].items():
        if sha256(Path(path)) != expected:
            raise ValueError(f"Frozen TAPT input changed: {path}")
    return lock


def validate_run(config, stage, arm, seed, smoke=False, recovery=False):
    folder = run_folder(config, stage, arm, seed, smoke, recovery)
    result, meta = read_json(folder / "result.json"), read_json(folder / "metadata.json")
    for key, expected in {"stage": stage, "arm": arm, "seed": seed, "smoke_only": smoke,
                          "recovery": recovery, "test_loaded": False, "code_sha256": code_hashes(),
                          "config_sha256": sha256(MASTER),
                          "bundle_sha256": sha256(ROOT / config["data_dir"] / "bundle.json")}.items():
        if result.get(key) != expected or meta.get(key) != expected:
            raise ValueError(f"Run identity mismatch: {folder} {key}")
    history = read_json(folder / "history.json")
    epochs = 1 if smoke else (config["mlm_epochs"] if stage == "mlm" else 5)
    if (len(history) != epochs or result["updates_completed"] != epochs * meta["updates_per_epoch"]
            or [r["epoch"] for r in history] != list(range(1, epochs + 1))):
        raise ValueError("Incomplete training history")
    if stage == "mlm":
        if (result["class_labels_used"] or result["mlm_reads"] != ["mlm_train"]
                or sha256(folder / "final_encoder.pt") != result["encoder_sha256"]
                or result["selection"] != "fixed_final_mlm_epoch_no_dev"):
            raise ValueError("Invalid MLM artifact/selection")
    else:
        best = max(history, key=lambda r: r["primary_dev"]["macro_f1"])
        if best["epoch"] != result["best_epoch"] or best["primary_dev"] != result["primary_dev"]:
            raise ValueError("Earliest-best checkpoint selection mismatch")
        if sha256(folder / f'selected_epoch{result["best_epoch"]}.pt') != result["selected_model_sha256"]:
            raise ValueError("Selected classifier artifact changed")
        path = folder / "dev_predictions.jsonl"
        if sha256(path) != result["dev_predictions_sha256"]:
            raise ValueError("Predictions changed")
        _, views, _ = load_inputs(config, "classifier", smoke)
        records = [json.loads(line) for line in path.read_text().splitlines()]
        from tools.run_native_baselines import validate_probabilities
        validate_probabilities(records)
        predictions = align_predictions(records, views["dev"])
        score = metrics([r["main_label"] for r in views["dev"]], predictions)
        if score["confusion_matrix"] != result["primary_dev"]["confusion_matrix"]:
            raise ValueError("Recomputed confusion matrix mismatch")
        if abs(score["macro_f1"] - result["primary_dev"]["macro_f1"]) > 1e-12:
            raise ValueError("Recomputed F1 mismatch")
    return result


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        if not torch.equal(a, b):
            raise ValueError("Recovery tensor mismatch")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("Recovery dictionary keys differ")
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise ValueError("Recovery sequence length mismatch")
        for left, right in zip(a, b):
            assert_nested_equal(left, right)
    elif a != b:
        raise ValueError("Recovery scalar mismatch")


def recovery_check(config, stage, arm):
    a = run_folder(config, stage, arm, 42, True)
    b = run_folder(config, stage, arm, 42, True, True)
    left = torch.load(a / "last_checkpoint.pt", map_location="cpu", weights_only=True)
    right = torch.load(b / "last_checkpoint.pt", map_location="cpu", weights_only=True)
    for key in ("model", "optimizer", "scheduler", "scaler", "rng", "update", "epoch", "next_batch", "masked_tokens"):
        assert_nested_equal(left[key], right[key])
    if stage == "classifier" and (a / "dev_predictions.jsonl").read_bytes() != (b / "dev_predictions.jsonl").read_bytes():
        raise ValueError("Recovered predictions differ")


def summary(config, results, smoke):
    classifier = [r for r in results if r["stage"] == "classifier"]
    by_arm, paired = {}, []
    for arm in ("control", "tapt"):
        selected = [r for r in classifier if r["arm"] == arm]
        values = [r["primary_dev"]["macro_f1"] for r in selected]
        by_arm[arm] = {"n": len(values), "mean_macro_f1": statistics.mean(values) if values else None,
                       "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                       "by_seed": {str(r["seed"]): r["primary_dev"] for r in selected}}
    common = by_arm["control"]["by_seed"].keys() & by_arm["tapt"]["by_seed"].keys()
    for seed in sorted(common):
        paired.append({"seed": int(seed), "macro_delta": by_arm["tapt"]["by_seed"][seed]["macro_f1"] - by_arm["control"]["by_seed"][seed]["macro_f1"]})
    total = 3 if smoke else 9
    report = {"complete": len(results) == total, "completed_jobs": len(results), "total_jobs": total,
              "completed_mlm_jobs": sum(r["stage"] == "mlm" for r in results), "smoke_only": smoke,
              "summary": by_arm, "paired": paired, "test_loaded": False, "updated_at": now(),
              "interpretation": "Status only until all paired seeds complete; reused dev, extra MLM compute"}
    if not smoke and report["complete"]:
        control = by_arm["control"]["by_seed"]
        adapted = by_arm["tapt"]["by_seed"]
        difference = lambda index: statistics.mean(adapted[s]["per_class"][index]["recall"] - control[s]["per_class"][index]["recall"] for s in common)
        checks = {"macro_gain": statistics.mean(r["macro_delta"] for r in paired) >= config["screen"]["macro_gain"],
                  "paired_wins": sum(r["macro_delta"] > 0 for r in paired) >= config["screen"]["paired_wins"],
                  "off_recall_guard": difference(1) >= -config["screen"]["max_off_hate_recall_drop"],
                  "hate_recall_guard": difference(2) >= -config["screen"]["max_off_hate_recall_drop"],
                  "clean_fpr_guard": -difference(0) <= config["screen"]["max_clean_fpr_increase"]}
        report["screen"] = {"checks": checks, "passed": all(checks.values()), "not_a_significance_test": True}
    destination = ROOT / config["smoke_output_dir" if smoke else "output_dir"]
    write_json(destination / "suite_summary.json", report)
    return report


def queue(config, smoke=False):
    lock = verify_lock(config)
    out = ROOT / config["output_dir"]
    if not smoke:
        proof = read_json(ROOT / config["smoke_output_dir"] / "verified_smoke.json")
        if not proof["passed"] or proof["code_sha256"] != code_hashes() or proof["lock_sha256"] != sha256(out / "suite_lock.json"):
            raise ValueError("Current real smoke/recovery proof required")
    guard = out / "active_queue.lock"
    if guard.exists():
        previous = read_json(guard)
        if psutil.pid_exists(previous["pid"]) and psutil.Process(previous["pid"]).create_time() == previous["create_time"]:
            raise RuntimeError("TAPT queue already active")
        guard.unlink()
    from tools.run_native_span_weight import other_workers, stop_worker
    if other_workers():
        raise RuntimeError("Another journal worker is active")
    with guard.open("x") as stream:
        json.dump({"pid": os.getpid(), "create_time": psutil.Process().create_time()}, stream)
    destination = ROOT / config["smoke_output_dir" if smoke else "output_dir"]
    destination.mkdir(parents=True, exist_ok=True)
    ledger_path = out / "budget_ledger.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"charged_seconds": 0., "attempts": [], "slots": [], "active": None}
    # Allow for the heartbeat interval when charging an abruptly interrupted attempt.
    if ledger["active"]:
        ledger["charged_seconds"] += ledger["active"]["seconds"] + 10
        ledger["attempts"].append(dict(ledger["active"], state="interrupted"))
        ledger["active"] = None
    results, child, awake = [], None, False
    state = {"state": "starting", "pid": os.getpid(), "smoke_only": smoke, "test_loaded": False}

    def update(**values):
        state.update(values, updated_at=now())
        write_json(destination / "queue_state.json", state)

    def worker(stage, arm, seed, recovery=False, stop=False):
        nonlocal child
        verify_lock(config)
        if (out / "STOP_REQUESTED").exists():
            return 75
        resources(config)
        remaining = config["max_worker_seconds"] - ledger["charged_seconds"]
        if remaining <= 0:
            raise RuntimeError("TAPT worker-time budget exhausted")
        slot = f"{stage}:{arm}:{seed}"
        if not smoke and slot not in ledger["slots"]:
            if len(ledger["slots"]) >= config["max_full_jobs"]:
                raise RuntimeError("Full-job budget exhausted")
            ledger["slots"].append(slot)
        folder = run_folder(config, stage, arm, seed, smoke, recovery)
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", "-m", "src.train_tapt", "--stage", stage, "--arm", arm,
                   "--seed", str(seed), "--max-seconds", str(remaining)]
        if smoke:
            command.append("--smoke")
        if recovery:
            command.append("--recovery")
        if stop:
            command.extend(["--stop-after-update", "1"])
        started = time.monotonic()
        ledger["active"] = {"slot": slot, "smoke": smoke, "recovery": recovery, "seconds": 0., "started_at": now()}
        with (folder / "console.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen(command, cwd=ROOT, env=offline_env(), stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            update(state="running", current={"stage": stage, "arm": arm, "seed": seed, "recovery": recovery}, child_pid=child.pid)
            while child.poll() is None:
                ledger["active"]["seconds"] = time.monotonic() - started
                write_json(ledger_path, ledger)
                if ledger["charged_seconds"] + ledger["active"]["seconds"] > config["max_worker_seconds"] + 300:
                    stop_worker(child)
                    raise RuntimeError("Worker exceeded checkpoint grace period")
                time.sleep(5)
            code = child.returncode
            child = None
        ledger["active"]["seconds"] = time.monotonic() - started
        ledger["charged_seconds"] += ledger["active"]["seconds"]
        ledger["attempts"].append(dict(ledger["active"], returncode=code))
        ledger["active"] = None
        write_json(ledger_path, ledger)
        if code not in (0, 75):
            raise RuntimeError(f"Worker failed ({code}): {folder / 'console.log'}")
        return code

    try:
        if os.name == "nt":
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Cannot prevent system sleep")
        summary(config, results, smoke)
        for seed in ([42] if smoke else config["seeds"]):
            for stage, arm in (("mlm", "tapt"), ("classifier", "control"), ("classifier", "tapt")):
                update(state="validating_inputs", current={"stage": stage, "arm": arm, "seed": seed})
                folder = run_folder(config, stage, arm, seed, smoke)
                if not (folder / "result.json").exists() and worker(stage, arm, seed) == 75:
                    update(state="paused", child_pid=None)
                    return
                result = validate_run(config, stage, arm, seed, smoke)
                results.append(result)
                if smoke:
                    recovery = run_folder(config, stage, arm, seed, True, True)
                    if not (recovery / "result.json").exists():
                        if not (recovery / "last_checkpoint.pt").exists():
                            if worker(stage, arm, seed, recovery=True, stop=True) != 75:
                                raise ValueError("Recovery smoke failed to checkpoint-stop")
                        if worker(stage, arm, seed, recovery=True) == 75:
                            update(state="paused", child_pid=None)
                            return
                    validate_run(config, stage, arm, seed, True, True)
                    recovery_check(config, stage, arm)
                if stage == "classifier" and arm == "tapt":
                    control = read_json(run_folder(config, stage, "control", seed, smoke) / "metadata.json")
                    adapted = read_json(folder / "metadata.json")
                    for key in ("initial_head_sha256", "original_encoder_sha256", "initial_rng_sha256", "parameters", "row_fingerprints"):
                        if control[key] != adapted[key]:
                            raise ValueError(f"Paired classifier mismatch: {key}")
                summary(config, results, smoke)
                update(completed_jobs=len(results), child_pid=None)
        verify_lock(config)
        if smoke:
            write_json(destination / "verified_smoke.json", {"passed": True, "code_sha256": code_hashes(),
                       "lock_sha256": sha256(out / "suite_lock.json"), "exact_recovery_stages": 3, "test_loaded": False})
        update(state="complete", current=None, child_pid=None)
    except BaseException as error:
        if child is not None and child.poll() is None:
            (out / "STOP_REQUESTED").touch()
            try:
                child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                stop_worker(child)
        if ledger["active"]:
            ledger["charged_seconds"] += ledger["active"]["seconds"]
            ledger["attempts"].append(dict(ledger["active"], state="failed", error=str(error)))
            ledger["active"] = None
            write_json(ledger_path, ledger)
        update(state="failed", error=str(error), child_pid=None)
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        guard.unlink(missing_ok=True)


def status(config):
    root = ROOT / config["output_dir"]
    state = read_json(root / "queue_state.json") if (root / "queue_state.json").exists() else {"state": "not_started"}
    current = state.get("current")
    if current:
        folder = run_folder(config, current["stage"], current["arm"], current["seed"])
        if (folder / "progress.json").exists():
            state["progress"] = read_json(folder / "progress.json")
    if (root / "suite_summary.json").exists():
        s = read_json(root / "suite_summary.json")
        state["completed_jobs"], state["total_jobs"] = s["completed_jobs"], s["total_jobs"]
    print(json.dumps(state, indent=2))


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "smoke", "full", "launch", "status", "pause", "resume"):
        modes.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    config = read_json(MASTER)
    validate_master(config)
    out = ROOT / config["output_dir"]
    if args.prepare:
        prepare(config)
    elif args.status:
        status(config)
    elif args.pause:
        (out / "STOP_REQUESTED").touch()
        print("Pause requested; wait for queue state paused before shutdown")
    elif args.launch or args.resume:
        if args.resume:
            (out / "STOP_REQUESTED").unlink(missing_ok=True)
        elif (out / "STOP_REQUESTED").exists():
            raise RuntimeError("Paused; use explicit --resume")
        verify_lock(config)
        proof = read_json(ROOT / config["smoke_output_dir"] / "verified_smoke.json")
        if not proof["passed"] or proof["code_sha256"] != code_hashes():
            raise ValueError("Successful current smoke required")
        with (out / "supervisor.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen([sys.executable, "-u", "-m", "tools.run_tapt_v1", "--full"],
                cwd=ROOT, env=offline_env(), stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        write_json(out / "launcher.json", {"pid": child.pid, "started_at": now(), "command": "tools.run_tapt_v1 --full"})
        print(json.dumps({"launched_pid": child.pid, "log": str(out / "supervisor.log")}))
    else:
        queue(config, args.smoke)


if __name__ == "__main__":
    main()
