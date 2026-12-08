"""Bounded G2 preparation, fresh/recovery gate and six-run supervisor."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.reference_calibration import master_config as g1_master, verify_lock as g1_lock
from src.severity import (MASTER, code_hashes, environment, load_inputs, master_config, offline_env,
    resolved, run_folder, verify_lock)
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.audit_common import ROOT, clone_file, read_json, sha256, write_json
from tools.run_reference_calibration import active_workers, live_guard, nested_equal, now, probability_diagnostics, resources


def prepare(c):
    out, data = ROOT/c["output_dir"], ROOT/c["data_dir"]
    if (out/"suite_lock.json").exists():
        verify_lock(c)
        print("Existing G2 preparation verified; clone unchanged")
        return
    if data.exists():
        raise FileExistsError("Partial G2 preparation exists; inspect before overwrite")
    available = resources(c)
    old_lock = g1_lock(g1_master())
    bundle_path = ROOT/c["source_bundle"]
    original = read_json(bundle_path)
    if original["test_loaded"] or set(original["splits"]) != {"train", "dev"}:
        raise ValueError("Only historical guarded train/dev allowed")
    if sha256(ROOT/c["library_wheel"]) != c["library_wheel_sha256"].upper() or environment()["coral-pytorch"] != "1.4.0":
        raise ValueError("Pinned release wheel/library mismatch")
    inputs = dict(old_lock["input_sha256"])
    entries = {}
    token_hashes = {}
    for split, source in original["splits"].items():
        path = ROOT/source["path"]
        if sha256(path) != source["sha256"]:
            raise ValueError("Source tensor changed")
        clone = clone_file(path, data/f"{split}.pt", ROOT)
        entries[split] = {"path": clone["path"], "sha256": clone["sha256"], "rows": source["rows"]}
        inputs[str(path)] = source["sha256"]
        inputs[str(ROOT/clone["path"])] = clone["sha256"]
        values = torch.load(path, weights_only=True, map_location="cpu")
        token_hashes[split] = {hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in values["input_ids"]}
    if token_hashes["train"] & token_hashes["dev"]:
        raise ValueError("Identical model inputs across protected splits")
    new_bundle = data/"bundle.json"
    write_json(new_bundle, {"splits": entries, "test_loaded": False, "source_bundle_sha256": sha256(bundle_path),
        "source_sha256": inputs.copy(), "guard": {"test_reopened": False, "train_dev_identical_inputs": 0}})
    views, datasets = load_inputs(c)
    if ([len(views[s]) for s in ("train", "dev")] != [16913, 2120]
            or torch.bincount(datasets["train"].values["main_labels"], minlength=3).tolist() != [10326, 3331, 3256]):
        raise ValueError("Native cohort/labels differ")
    for p in (MASTER, ROOT/c["protocol"], ROOT/c["reference_config"], bundle_path, new_bundle,
              ROOT/c["library_wheel"], ROOT/"experiments/reference_calibration_v1/suite_lock.json",
              ROOT/"experiments/reference_calibration_v1/suite_summary.json"):
        inputs[str(p)] = sha256(p)
    runtime = {"gpu": torch.cuda.get_device_name(), "driver": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()}
    write_json(out/"suite_lock.json", {"master": c, "input_sha256": inputs, "code_sha256": code_hashes(),
        "environment": environment(), "runtime_at_preparation": runtime, "resources": available,
        "created_at": now(), "test_loaded": False})
    verify_lock(c)
    print(json.dumps({"prepared": True, "rows": [16913, 2120], "resources": available, "runtime": runtime, "test_loaded": False}))


def validate_run(c, arm, seed, smoke=False, probe="primary"):
    folder = run_folder(c, arm, seed, smoke, probe)
    result, meta = read_json(folder/"result.json"), read_json(folder/"metadata.json")
    expected = {"master_sha256": sha256(MASTER), "lock_sha256": sha256(ROOT/c["output_dir"]/"suite_lock.json"),
        "code_sha256": code_hashes(), "arm": arm, "seed": seed, "smoke_only": smoke, "probe": probe, "test_loaded": False}
    if any(result.get(k) != v or meta.get(k) != v for k, v in expected.items()):
        raise ValueError("G2 run identity differs")
    base = resolved(c, smoke)
    rt = meta["runtime"]
    if (meta["config"] != base or meta["environment"] != environment() or meta["auxiliary_supervision_used"]
            or rt["attention_implementation"] != "eager" or not rt["strict_deterministic"] or rt["warn_only"]
            or rt["matmul_tf32"] or rt["cudnn_tf32"] or rt["cudnn_benchmark"]
            or rt["cublas_workspace"] != ":4096:8" or meta["decoder"] != c["decoder"]):
        raise ValueError("Run recipe/runtime differs")
    history = read_json(folder/"history.json")
    if ([h["epoch"] for h in history] != list(range(1, base["epochs"]+1))
            or result["epochs_completed"] != base["epochs"]
            or result["updates_completed"] != base["epochs"]*meta["updates_per_epoch"]):
        raise ValueError("Run epoch budget incomplete")
    best = max(history, key=lambda h: h["primary_dev"]["macro_f1"])
    if best["epoch"] != result["best_epoch"] or best["primary_dev"] != result["primary_dev"]:
        raise ValueError("Earliest-best selection differs")
    for p, key in ((folder/f'selected_epoch{result["best_epoch"]}.pt', "selected_model_sha256"),
                   (folder/"dev_predictions.jsonl", "dev_predictions_sha256")):
        if sha256(p) != result[key]:
            raise ValueError("Selected G2 artifact changed")
    records = [json.loads(line) for line in (folder/"dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    calibration = probability_diagnostics(records)
    views, _ = load_inputs(c, smoke)
    pred = align_predictions(records, views["dev"])
    score = metrics([r["main_label"] for r in views["dev"]], pred)
    if score["confusion_matrix"] != result["primary_dev"]["confusion_matrix"] or abs(score["macro_f1"]-result["primary_dev"]["macro_f1"]) > 1e-12:
        raise ValueError("Saved metrics do not reproduce")
    if arm == "corn":
        flat = read_json(run_folder(c, "flat_ce", seed, smoke)/"metadata.json")
        for key in ("initial_encoder_sha256", "initial_rng_sha256", "first64_train_order_sha256", "rows", "runtime", "class_counts_train_only"):
            if meta[key] != flat[key]:
                raise ValueError(f"Paired G2 initialization/runtime differs: {key}")
    return dict(result, calibration=calibration)


def exact_probe(c, arm, other):
    left = run_folder(c, arm, 42, True)
    right = run_folder(c, arm, 42, True, other)
    a = torch.load(left/"last_checkpoint.pt", map_location="cpu", weights_only=True)
    b = torch.load(right/"last_checkpoint.pt", map_location="cpu", weights_only=True)
    for key in ("model", "optimizer", "scheduler", "scaler", "rng", "update", "epoch", "next_batch", "best", "best_epoch", "losses"):
        nested_equal(a[key], b[key])
    if len(a["history"]) != len(b["history"]):
        raise ValueError("Probe history length differs")
    for x, y in zip(a["history"], b["history"]):
        nested_equal({k: v for k, v in x.items() if k != "elapsed_seconds"}, {k: v for k, v in y.items() if k != "elapsed_seconds"})
    if (left/"dev_predictions.jsonl").read_bytes() != (right/"dev_predictions.jsonl").read_bytes():
        raise ValueError("Fresh/recovered predictions differ")
    if read_json(left/"result.json")["selected_model_state_sha256"] != read_json(right/"result.json")["selected_model_state_sha256"]:
        raise ValueError("Fresh/recovered selected model differs")


def summarize(c, results, smoke):
    summary = {}
    for arm in c["arms"]:
        selected = [r for r in results if r["arm"] == arm]
        values = [r["primary_dev"]["macro_f1"] for r in selected]
        summary[arm] = {"n": len(values), "mean_macro_f1": statistics.mean(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values)>1 else None,
            "by_seed": {str(r["seed"]): r for r in selected}}
    total = 2 if smoke else 6
    data = {"complete": len(results)==total, "completed_runs": len(results), "total_runs": total,
        "smoke_only": smoke, "test_loaded": False, "summary": summary, "updated_at": now(),
        "interpretation": "Development screen, changed runtime from G1, head+objective package comparison"}
    if not smoke and data["complete"]:
        deltas, recalls = [], [[], [], []]
        for seed in c["seeds"]:
            a, b = [summary[arm]["by_seed"][str(seed)]["primary_dev"] for arm in ("corn", "flat_ce")]
            deltas.append(a["macro_f1"]-b["macro_f1"])
            for i in range(3):
                recalls[i].append(a["per_class"][i]["recall"]-b["per_class"][i]["recall"])
        checks = {"macro_gain": statistics.mean(deltas)>=.005, "wins": sum(x>0 for x in deltas)>=2,
            "off_recall": statistics.mean(recalls[1])>=-.01, "hate_recall": statistics.mean(recalls[2])>=-.01,
            "clean_fpr": -statistics.mean(recalls[0])<=.005}
        old = read_json(ROOT/"experiments/reference_calibration_v1/suite_summary.json")["summary"]["a0"]
        data["corn_minus_flat"] = {"by_seed": dict(zip(map(str,c["seeds"]), deltas)), "mean_delta": statistics.mean(deltas),
            "checks": checks, "passed": all(checks.values()), "not_significance": True}
        data["g1_a0_context_only"] = {"mean": old["mean_macro_f1"], "runtime_matched": False,
            "corn_minus_a0_mean": summary["corn"]["mean_macro_f1"]-old["mean_macro_f1"],
            "practical_gain_ge_005": summary["corn"]["mean_macro_f1"]-old["mean_macro_f1"]>=.005}
    write_json(ROOT/c["smoke_output_dir" if smoke else "output_dir"]/"suite_summary.json", data)


def queue(c, smoke=False):
    verify_lock(c)
    out, dest = ROOT/c["output_dir"], ROOT/c["smoke_output_dir" if smoke else "output_dir"]
    if not smoke:
        proof = read_json(ROOT/c["smoke_output_dir"]/"verified_smoke.json")
        if not proof["passed"] or proof["code_sha256"] != code_hashes() or proof["lock_sha256"] != sha256(out/"suite_lock.json"):
            raise ValueError("Matching fresh-process/recovery smoke required")
    guard = out/"active_queue.lock"
    if live_guard(guard) or active_workers():
        raise RuntimeError("Another journal worker/queue is active")
    guard.unlink(missing_ok=True)
    with guard.open("x") as f:
        json.dump({"pid": os.getpid(), "create_time": psutil.Process().create_time()}, f)
    ledger_path = out/"budget_ledger.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"charged_seconds": 0., "smoke_seconds": 0., "slots": [], "attempts": [], "active": None}
    if ledger["active"]:
        charged = ledger["active"]["seconds"]+30
        ledger["charged_seconds"] += charged
        if ledger["active"]["smoke"]:
            ledger["smoke_seconds"] += charged
        ledger["attempts"].append(dict(ledger["active"], state="interrupted"))
        ledger["active"] = None
        write_json(ledger_path, ledger)
    state, child, awake, results = {"state": "starting", "pid": os.getpid(), "smoke_only": smoke, "test_loaded": False}, None, False, []

    def update(**values):
        state.update(values, updated_at=now())
        write_json(dest/"queue_state.json", state)

    def worker(arm, seed, probe="primary", stop=False):
        nonlocal child
        verify_lock(c)
        if (out/"STOP_REQUESTED").exists():
            return 75
        resources(c)
        remaining = min(c["max_attempt_seconds"], c["max_worker_seconds"]-ledger["charged_seconds"])
        if smoke:
            remaining = min(remaining, c["max_smoke_worker_seconds"]-ledger["smoke_seconds"])
        if remaining <= 0:
            raise RuntimeError("G2 cumulative worker budget exhausted")
        slot = f"{arm}:{seed}"
        if not smoke and slot not in ledger["slots"]:
            if len(ledger["slots"]) >= c["max_full_runs"]:
                raise RuntimeError("Six full slots exhausted")
            ledger["slots"].append(slot)
        folder = run_folder(c, arm, seed, smoke, probe)
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", "-m", "src.train_severity", "--arm", arm, "--seed", str(seed),
               "--probe", probe, "--max-seconds", str(remaining)]
        if smoke:
            cmd.append("--smoke")
        if stop:
            cmd.extend(["--stop-after-update", "1"])
        ledger["active"] = {"slot": slot, "smoke": smoke, "probe": probe, "seconds": 0., "started_at": now()}
        write_json(ledger_path, ledger)
        start = time.monotonic()
        with (folder/"console.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen(cmd, cwd=ROOT, env=offline_env(), stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            update(state="running", current={"arm":arm,"seed":seed,"probe":probe}, child_pid=child.pid)
            while child.poll() is None:
                ledger["active"]["seconds"] = time.monotonic()-start
                write_json(ledger_path, ledger)
                if ledger["active"]["seconds"] > remaining+180:
                    raise RuntimeError("G2 worker exceeded checkpoint grace period")
                time.sleep(5)
            code, child = child.returncode, None
        spent = time.monotonic()-start
        ledger["charged_seconds"] += spent
        if smoke:
            ledger["smoke_seconds"] += spent
        ledger["attempts"].append(dict(ledger["active"], seconds=spent, returncode=code))
        ledger["active"] = None
        write_json(ledger_path, ledger)
        if code not in (0,75):
            raise RuntimeError(f"G2 worker failed ({code}): {folder/'console.log'}")
        return code

    try:
        if os.name=="nt":
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Cannot inhibit sleep during G2")
        summarize(c, results, smoke)
        for seed in ([42] if smoke else c["seeds"]):
            for arm in c["arms"]:
                update(state="validating_inputs", current={"arm":arm,"seed":seed,"probe":"primary"}, child_pid=None)
                if not (run_folder(c,arm,seed,smoke)/"result.json").exists() and worker(arm,seed)==75:
                    update(state="paused", child_pid=None)
                    return
                result = validate_run(c,arm,seed,smoke)
                results.append(result)
                summarize(c,results,smoke)
                if smoke:
                    for probe in ("repeat","recovery"):
                        folder = run_folder(c,arm,seed,True,probe)
                        if not (folder/"result.json").exists():
                            if probe=="recovery" and not (folder/"last_checkpoint.pt").exists():
                                if worker(arm,seed,probe,True)!=75:
                                    raise ValueError("Recovery did not checkpoint-pause")
                            if worker(arm,seed,probe)==75:
                                update(state="paused",child_pid=None)
                                return
                        validate_run(c,arm,seed,True,probe)
                        exact_probe(c,arm,probe)
                update(completed_runs=len(results),child_pid=None)
        verify_lock(c)
        if smoke:
            if ledger["smoke_seconds"] > c["max_smoke_worker_seconds"]:
                raise RuntimeError("Smoke budget exceeded; do not launch full queue")
            write_json(dest/"verified_smoke.json", {"passed":True,"code_sha256":code_hashes(),
                "lock_sha256":sha256(out/"suite_lock.json"),"fresh_process_repeat_exact_both_arms":True,
                "interrupted_resume_exact_both_arms":True,"smoke_worker_seconds":ledger["smoke_seconds"],
                "peak_cuda_allocated_gib":max(r["peak_cuda_allocated_gib"] for r in results),
                "primary_run_seconds":{r["arm"]:r["elapsed_seconds"] for r in results},"test_loaded":False,"created_at":now()})
        update(state="complete",current=None,child_pid=None)
    except BaseException as error:
        if child is not None and child.poll() is None:
            (out/"STOP_REQUESTED").touch()
            try:
                child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                process=psutil.Process(child.pid)
                for sub in process.children(recursive=True):
                    sub.terminate()
                process.terminate()
                child.wait(timeout=30)
        if ledger["active"]:
            spent=ledger["active"]["seconds"]
            ledger["charged_seconds"]+=spent
            if smoke:
                ledger["smoke_seconds"]+=spent
            ledger["attempts"].append(dict(ledger["active"],state="failed",error=str(error)))
            ledger["active"]=None
            write_json(ledger_path,ledger)
        update(state="failed",error=str(error),child_pid=None)
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        guard.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","smoke","full","launch","resume","pause","status"])
    a=p.parse_args()
    c=master_config()
    out=ROOT/c["output_dir"]
    if a.action=="prepare":
        prepare(c)
    elif a.action=="pause":
        (out/"STOP_REQUESTED").touch()
        print("Pause requested; wait for state=paused before shutdown")
    elif a.action=="status":
        state=read_json(out/"queue_state.json") if (out/"queue_state.json").exists() else {"state":"not_started"}
        state["supervisor_alive"]=live_guard(out/"active_queue.lock")
        if state.get("current"):
            v=state["current"]
            path=run_folder(c,v["arm"],v["seed"])/"progress.json"
            if path.exists():
                state["progress"]=read_json(path)
        if (out/"suite_summary.json").exists():
            s=read_json(out/"suite_summary.json")
            state.update(completed_runs=s["completed_runs"],total_runs=s["total_runs"])
        print(json.dumps(state,indent=2))
    elif a.action in ("launch","resume"):
        verify_lock(c)
        if live_guard(out/"active_queue.lock") or active_workers():
            raise RuntimeError("Another queue/worker is active")
        proof=read_json(ROOT/c["smoke_output_dir"]/"verified_smoke.json")
        if not proof["passed"] or proof["code_sha256"]!=code_hashes():
            raise ValueError("Matching G2 smoke required")
        if a.action=="resume":
            (out/"STOP_REQUESTED").unlink(missing_ok=True)
        if (out/"STOP_REQUESTED").exists():
            raise RuntimeError("Paused; explicit resume required")
        with (out/"supervisor.log").open("a",encoding="utf-8") as log:
            child=subprocess.Popen([sys.executable,"-u","-m","tools.run_severity","full"],cwd=ROOT,env=offline_env(),
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        write_json(out/"launcher.json",{"pid":child.pid,"created_at":now()})
        print(json.dumps({"launched_pid":child.pid,"log":str(out/"supervisor.log")}))
    else:
        queue(c,a.action=="smoke")


if __name__=="__main__":
    main()
