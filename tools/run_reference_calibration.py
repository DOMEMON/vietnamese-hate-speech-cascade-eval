"""Prepare and supervise the nine-run G1 queue, with smoke and recovery gates."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.native_baselines import load_data
from src.reference_calibration import (MASTER, code_hashes, environment, load_inputs,
    master_config, resolved, run_folder, stopping, verify_lock)
from src.train_full import atomic_save
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.audit_common import ROOT, read_json, sha256, write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def offline_env():
    return dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")


def resources(c):
    disk = shutil.disk_usage(ROOT).free / 2**30
    ram = psutil.virtual_memory().available / 2**30
    if disk < c["min_free_disk_gib"] or ram < 3:
        raise RuntimeError("Insufficient free disk/RAM")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < c["min_free_gpu_gib"] * 2**30:
        raise RuntimeError("Insufficient free CUDA memory")
    return {"disk_free_gib": disk, "ram_free_gib": ram,
            "cuda_free_gib": torch.cuda.mem_get_info()[0] / 2**30, "gpu": torch.cuda.get_device_name()}


def prepare(c):
    out, data = ROOT / c["output_dir"], ROOT / c["data_dir"]
    if (out / "suite_lock.json").exists():
        verify_lock(c)
        print("Existing preparation verified; no input rewritten")
        return
    if data.exists():
        raise FileExistsError("Partial preparation exists; inspect rather than overwrite")
    available = resources(c)
    base_path = ROOT / c["reference_config"]
    base = read_json(base_path)
    views, fingerprints, datasets, _ = load_data(base)
    if [len(views[k]) for k in ("train", "dev")] != [16913, 2120]:
        raise ValueError("Unexpected native cohort")
    source_bundle_path = ROOT / base["baseline_bundle"]
    source_bundle = read_json(source_bundle_path)
    manifest_path = ROOT / base["data_dir"] / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest["test_loaded"] or set(manifest["files"]) != {"train", "dev"}:
        raise ValueError("Unexpected native data scope")
    paths = [base_path, source_bundle_path, manifest_path,
             *[ROOT / e["path"] for e in source_bundle["tensors"].values()],
             *[ROOT / e["path"] for e in manifest["files"].values()]]
    inputs = {str(p): sha256(p) for p in paths}
    for path, expected in source_bundle["resources"].items():
        if sha256(Path(path)) != expected:
            raise ValueError("Pinned model/tokenizer resource changed")
        inputs[path] = expected
    if {r["group_id"] for r in views["train"]} & {r["group_id"] for r in views["dev"]}:
        raise ValueError("Connected-group leakage")
    hashes = {k: {hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in d.values["input_ids"]}
              for k, d in datasets.items()}
    if hashes["train"] & hashes["dev"]:
        raise ValueError("Identical train/dev model inputs")
    data.mkdir(parents=True)
    splits = {}
    for split in ("train", "dev"):
        path = data / f"{split}.pt"
        atomic_save(datasets[split].values, path)
        clone = torch.load(path, map_location="cpu", weights_only=True)
        if any(not torch.equal(v, clone[k]) for k, v in datasets[split].values.items()):
            raise ValueError("Cloned tensors differ")
        rows = [{k: r[k] for k in ("row_id", "group_id", "main_label")} for r in views[split]]
        splits[split] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "rows": rows}
        inputs[str(path)] = sha256(path)
    bundle_path = data / "bundle.json"
    write_json(bundle_path, {"splits": splits, "source_sha256": inputs.copy(), "test_loaded": False,
        "fingerprints": fingerprints, "guard": {"train_dev_groups_overlap": 0, "identical_model_inputs_overlap": 0,
        "historical_manifest_sha256": sha256(manifest_path), "test_reopened": False}})
    for p in (MASTER, ROOT / c["protocol"], bundle_path):
        inputs[str(p)] = sha256(p)
    for path, expected in inputs.items():
        if sha256(Path(path)) != expected:
            raise ValueError("Source/clone changed during preparation")
    write_json(out / "suite_lock.json", {"master": c, "input_sha256": inputs, "code_sha256": code_hashes(),
        "environment": environment(), "resources": available, "test_loaded": False, "created_at": now()})
    verify_lock(c)
    print(json.dumps({"prepared": True, "rows": [16913, 2120], "resources": available, "test_loaded": False}))


def probability_diagnostics(records):
    p = np.asarray([r["probabilities"] for r in records], dtype=float)
    gold = np.asarray([r["gold"] for r in records])
    if (p.shape != (len(records), 3) or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-5)
            or not np.array_equal(p.argmax(1), [r["prediction"] for r in records])):
        raise ValueError("Invalid exported probabilities")
    confidence, correct = p.max(1), p.argmax(1) == gold
    ece = 0.
    bins = np.minimum((confidence * 15).astype(int), 14)
    for b in range(15):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return {"ece_15_bins": float(ece), "brier_multiclass": float(np.square(p - np.eye(3)[gold]).sum(1).mean()),
            "nll": float(-np.log(np.clip(p[np.arange(len(gold)), gold], 1e-12, 1)).mean())}


def validate_run(c, arm, seed, smoke=False, recovery=False):
    folder = run_folder(c, arm, seed, smoke, recovery)
    r, meta = read_json(folder / "result.json"), read_json(folder / "metadata.json")
    identity = {"master_sha256": sha256(MASTER), "lock_sha256": sha256(ROOT / c["output_dir"] / "suite_lock.json"),
                "code_sha256": code_hashes(), "arm": arm, "seed": seed,
                "smoke_only": smoke, "recovery": recovery, "test_loaded": False}
    if any(r.get(k) != v or meta.get(k) != v for k, v in identity.items()):
        raise ValueError("Completed run identity mismatch")
    base = resolved(c, arm, smoke)
    if meta["config"] != base or meta["environment"] != environment() or meta["auxiliary_supervision_used"]:
        raise ValueError("Run config/runtime mismatch")
    history = read_json(folder / "history.json")
    n = len(history)
    if (not 0 < n <= base["epochs"] or [h["epoch"] for h in history] != list(range(1, n + 1))
            or r["epochs_completed"] != n or r["updates_completed"] != n * meta["updates_per_epoch"]
            or (n < base["epochs"] and not stopping(history, base["patience"]))
            or any(stopping(history[:i], base["patience"]) for i in range(1, n))):
        raise ValueError("Invalid early stopping history")
    best = max(history, key=lambda h: h["primary_dev"]["macro_f1"])
    if best["epoch"] != r["best_epoch"] or best["primary_dev"] != r["primary_dev"]:
        raise ValueError("Selected model does not reproduce earliest best dev score")
    if any(h["drw_active"] != (base["class_balanced"] and h["epoch"] >= base["drw_start_epoch"]) for h in history):
        raise ValueError("Weighting schedule differs")
    for path, key in ((folder / f'selected_epoch{r["best_epoch"]}.pt', "selected_model_sha256"),
                      (folder / "dev_predictions.jsonl", "dev_predictions_sha256")):
        if sha256(path) != r[key]:
            raise ValueError("Completed artifact hash changed")
    records = [json.loads(line) for line in (folder / "dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    diagnostic = probability_diagnostics(records)
    views, _ = load_inputs(c, smoke)
    predicted = align_predictions(records, views["dev"])
    score = metrics([v["main_label"] for v in views["dev"]], predicted)
    if score["confusion_matrix"] != r["primary_dev"]["confusion_matrix"] or abs(score["macro_f1"] - r["primary_dev"]["macro_f1"]) > 1e-12:
        raise ValueError("Prediction-derived metrics disagree")
    if arm != "a0":
        control = read_json(run_folder(c, "a0", seed, smoke) / "metadata.json")
        for key in ("initial_model_sha256", "initial_rng_sha256", "parameters", "rows", "class_counts_train_only"):
            if meta[key] != control[key]:
                raise ValueError(f"Paired initialization/data differs: {key}")
    return dict(r, calibration=diagnostic)


def nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or not torch.equal(a, b):
            raise ValueError("Recovery tensor differs")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("Recovery mapping differs")
        for k in a:
            nested_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise ValueError("Recovery sequence differs")
        for x, y in zip(a, b):
            nested_equal(x, y)
    elif a != b:
        raise ValueError("Recovery state differs")


def recovery_check(c):
    left = run_folder(c, "a1", 42, True)
    right = run_folder(c, "a1", 42, True, True)
    a = torch.load(left / "last_checkpoint.pt", map_location="cpu", weights_only=True)
    b = torch.load(right / "last_checkpoint.pt", map_location="cpu", weights_only=True)
    for key in ("model", "optimizer", "scheduler", "scaler", "rng", "update", "epoch", "next_batch", "best", "best_epoch"):
        nested_equal(a[key], b[key])
    if (left / "dev_predictions.jsonl").read_bytes() != (right / "dev_predictions.jsonl").read_bytes():
        raise ValueError("Recovered predictions differ")
    aa, bb = read_json(left / "result.json"), read_json(right / "result.json")
    if aa["selected_model_state_sha256"] != bb["selected_model_state_sha256"]:
        raise ValueError("Recovered selected model differs")
    for ha, hb in zip(a["history"], b["history"]):
        nested_equal({k: v for k, v in ha.items() if k != "elapsed_seconds"},
                     {k: v for k, v in hb.items() if k != "elapsed_seconds"})


def summarize(c, results, smoke):
    by_arm = {}
    for arm in c["arms"]:
        runs = [r for r in results if r["arm"] == arm]
        values = [r["primary_dev"]["macro_f1"] for r in runs]
        by_arm[arm] = {"n": len(runs), "mean_macro_f1": statistics.mean(values) if values else None,
                       "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                       "by_seed": {str(r["seed"]): r for r in runs}}
    total = 3 if smoke else 9
    report = {"complete": len(results) == total, "completed_runs": len(results), "total_runs": total,
              "smoke_only": smoke, "test_loaded": False, "summary": by_arm, "updated_at": now(),
              "interpretation": "Dev-selected exploratory results; not final test or statistical proof"}
    if report["complete"] and not smoke:
        report["paired_contrasts"] = {}
        for treatment, control in (("a1", "a0"), ("a2", "a1"), ("a2", "a0")):
            delta, recall = [], [[], [], []]
            for seed in c["seeds"]:
                t, b = (by_arm[arm]["by_seed"][str(seed)]["primary_dev"] for arm in (treatment, control))
                delta.append(t["macro_f1"] - b["macro_f1"])
                for i in range(3):
                    recall[i].append(t["per_class"][i]["recall"] - b["per_class"][i]["recall"])
            guards = {"mean_gain": statistics.mean(delta) >= .005, "seed_wins": sum(d > 0 for d in delta) >= 2,
                      "off_recall": statistics.mean(recall[1]) >= -.01,
                      "hate_recall": statistics.mean(recall[2]) >= -.01,
                      "clean_fpr": -statistics.mean(recall[0]) <= .005}
            report["paired_contrasts"][f"{treatment}_minus_{control}"] = {
                "macro_delta_by_seed": dict(zip(map(str, c["seeds"]), delta)), "mean_delta": statistics.mean(delta),
                "screen": guards, "screen_passed": all(guards.values()), "not_significance": True}
    write_json(ROOT / c["smoke_output_dir" if smoke else "output_dir"] / "suite_summary.json", report)
    return report


def active_workers():
    found = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            command = " ".join(p.info["cmdline"] or [])
            if p.pid != os.getpid() and "python" in command.lower() and ("src.train_" in command or "tools.diagnose_native_gradients" in command):
                found.append({"pid": p.pid, "command": command})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def live_guard(path):
    if not path.exists():
        return False
    old = read_json(path)
    try:
        return psutil.Process(old["pid"]).create_time() == old["create_time"]
    except psutil.NoSuchProcess:
        return False


def queue(c, smoke=False):
    verify_lock(c)
    out = ROOT / c["output_dir"]
    dest = ROOT / c["smoke_output_dir" if smoke else "output_dir"]
    if not smoke:
        proof = read_json(ROOT / c["smoke_output_dir"] / "verified_smoke.json")
        if not proof["passed"] or proof["code_sha256"] != code_hashes() or proof["lock_sha256"] != sha256(out / "suite_lock.json"):
            raise ValueError("Matching real-model smoke/recovery proof required")
    guard = out / "active_queue.lock"
    if live_guard(guard) or active_workers():
        raise RuntimeError("Another training worker or G1 queue is active")
    guard.unlink(missing_ok=True)
    with guard.open("x") as f:
        json.dump({"pid": os.getpid(), "create_time": psutil.Process().create_time()}, f)
    ledger_path = out / "budget_ledger.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"charged_seconds": 0., "slots": [], "attempts": [], "active": None}
    if ledger["active"]:
        ledger["charged_seconds"] += ledger["active"]["seconds"] + 30
        ledger["attempts"].append(dict(ledger["active"], state="interrupted"))
        ledger["active"] = None
        write_json(ledger_path, ledger)
    state = {"state": "starting", "pid": os.getpid(), "smoke_only": smoke, "test_loaded": False}
    child, awake, results = None, False, []

    def update(**values):
        state.update(values, updated_at=now())
        write_json(dest / "queue_state.json", state)

    def worker(arm, seed, recovery=False, stop=False):
        nonlocal child
        verify_lock(c)
        if (out / "STOP_REQUESTED").exists():
            return 75
        resources(c)
        remaining = min(c["max_attempt_seconds"], c["max_worker_seconds"] - ledger["charged_seconds"])
        if remaining <= 0:
            raise RuntimeError("G1 worker-time budget exhausted")
        slot = f"{arm}:{seed}"
        if not smoke and slot not in ledger["slots"]:
            if len(ledger["slots"]) >= c["max_full_runs"]:
                raise RuntimeError("Nine full slots exhausted")
            ledger["slots"].append(slot)
        folder = run_folder(c, arm, seed, smoke, recovery)
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", "-m", "src.train_reference_calibration", "--arm", arm,
               "--seed", str(seed), "--max-seconds", str(remaining)]
        if smoke:
            cmd.append("--smoke")
        if recovery:
            cmd.append("--recovery")
        if stop:
            cmd.extend(["--stop-after-update", "1"])
        ledger["active"] = {"slot": slot, "smoke": smoke, "recovery": recovery, "seconds": 0., "started_at": now()}
        write_json(ledger_path, ledger)
        start = time.monotonic()
        with (folder / "console.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen(cmd, cwd=ROOT, env=offline_env(), stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            update(state="running", current={"arm": arm, "seed": seed, "recovery": recovery}, child_pid=child.pid)
            while child.poll() is None:
                ledger["active"]["seconds"] = time.monotonic() - start
                write_json(ledger_path, ledger)
                if ledger["active"]["seconds"] > remaining + 300:
                    raise RuntimeError("Worker exceeded time/checkpoint grace period")
                time.sleep(5)
            code = child.returncode
            child = None
        ledger["active"]["seconds"] = time.monotonic() - start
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
                raise RuntimeError("Cannot inhibit sleep during queue")
        summarize(c, results, smoke)
        for seed in ([42] if smoke else c["seeds"]):
            for arm in c["arms"]:
                update(state="validating_inputs", current={"arm": arm, "seed": seed}, child_pid=None)
                folder = run_folder(c, arm, seed, smoke)
                if not (folder / "result.json").exists() and worker(arm, seed) == 75:
                    update(state="paused", child_pid=None)
                    return
                result = validate_run(c, arm, seed, smoke)
                results.append(result)
                summarize(c, results, smoke)
                update(completed_runs=len(results))
        if smoke:
            folder = run_folder(c, "a1", 42, True, True)
            if not (folder / "result.json").exists():
                if not (folder / "last_checkpoint.pt").exists() and worker("a1", 42, True, True) != 75:
                    raise ValueError("Recovery test failed to checkpoint-pause")
                if worker("a1", 42, True) == 75:
                    update(state="paused", child_pid=None)
                    return
            validate_run(c, "a1", 42, True, True)
            recovery_check(c)
            write_json(dest / "verified_smoke.json", {"passed": True, "code_sha256": code_hashes(),
                "lock_sha256": sha256(out / "suite_lock.json"), "exact_resume_checked": True,
                "peak_cuda_allocated_gib": max(r["peak_cuda_allocated_gib"] for r in results),
                "run_elapsed_seconds": {r["arm"]: r["elapsed_seconds"] for r in results},
                "test_loaded": False, "created_at": now()})
        verify_lock(c)
        update(state="complete", current=None, child_pid=None)
    except BaseException as error:
        if child is not None and child.poll() is None:
            (out / "STOP_REQUESTED").touch()
            try:
                child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                # Only terminate our own child, never unrelated Python processes.
                process = psutil.Process(child.pid)
                for sub in process.children(recursive=True):
                    sub.terminate()
                process.terminate()
                child.wait(timeout=30)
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


def status(c):
    out = ROOT / c["output_dir"]
    state = read_json(out / "queue_state.json") if (out / "queue_state.json").exists() else {"state": "not_started"}
    state["supervisor_alive"] = live_guard(out / "active_queue.lock")
    if state.get("current"):
        v = state["current"]
        path = run_folder(c, v["arm"], v["seed"]) / "progress.json"
        if path.exists():
            state["progress"] = read_json(path)
    if (out / "suite_summary.json").exists():
        summary = read_json(out / "suite_summary.json")
        state.update(completed_runs=summary["completed_runs"], total_runs=summary["total_runs"])
    print(json.dumps(state, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "smoke", "full", "launch", "resume", "pause", "status"])
    args = parser.parse_args()
    c = master_config()
    out = ROOT / c["output_dir"]
    if args.action == "prepare":
        prepare(c)
    elif args.action == "status":
        status(c)
    elif args.action == "pause":
        (out / "STOP_REQUESTED").touch()
        print("Pause requested. Wait for state=paused before shutdown.")
    elif args.action in ("launch", "resume"):
        verify_lock(c)
        if live_guard(out / "active_queue.lock") or active_workers():
            raise RuntimeError("Queue/worker already active")
        if args.action == "resume":
            (out / "STOP_REQUESTED").unlink(missing_ok=True)
        proof = read_json(ROOT / c["smoke_output_dir"] / "verified_smoke.json")
        if not proof["passed"] or proof["code_sha256"] != code_hashes():
            raise ValueError("Successful smoke/recovery gate required")
        if (out / "STOP_REQUESTED").exists():
            raise RuntimeError("Paused: explicit resume required")
        with (out / "supervisor.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen([sys.executable, "-u", "-m", "tools.run_reference_calibration", "full"],
                cwd=ROOT, env=offline_env(), stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        write_json(out / "launcher.json", {"pid": child.pid, "created_at": now()})
        print(json.dumps({"launched_pid": child.pid, "log": str(out / "supervisor.log")}))
    else:
        queue(c, args.action == "smoke")


if __name__ == "__main__":
    main()
