"""P25 supervisor; isolated derivative of the active P21 queue, with prior-completion gate."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time

import psutil
import torch

from src.full_data_benchmark import environment, offline_env
from src.review_extension import reclaim
from src.matched_transfer import (MASTER, PLAN, PAC, PRIOR, code_hashes, load_inputs, master_config,
    preflight, lock_after_review, resolved, run_folder, verify_lock, workplace)
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.run_reference_calibration import active_workers, live_guard, nested_equal, now, probability_diagnostics, resources


def validate_run(c, arm, seed, smoke=False, probe="primary"):
    folder = run_folder(c, arm, seed, smoke, probe)
    result, meta = read_json(folder/"result.json"), read_json(folder/"metadata.json")
    expected = {"master_sha256": sha256(MASTER), "lock_sha256": sha256(ROOT/c["output_dir"]/"suite_lock.json"),
        "code_sha256": code_hashes(), "arm": arm, "seed": seed, "smoke_only": smoke, "probe": probe, "test_loaded": False}
    if any(result.get(k) != v or meta.get(k) != v for k, v in expected.items()):
        raise ValueError("benchmark run identity differs")
    base = resolved(c, arm, smoke)
    rt = meta["runtime"]
    if (meta["config"] != base or meta["environment"] != environment() or meta["auxiliary_supervision_used"]
            or rt["attention_implementation"] != "eager" or not rt["strict_deterministic"] or rt["warn_only"]
            or rt["matmul_tf32"] or rt["cudnn_tf32"] or rt["cudnn_benchmark"]
            or rt["cublas_workspace"] != ":4096:8" or meta["decoder"] != "argmax"):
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
            raise ValueError("Selected benchmark artifact changed")
    records = [json.loads(line) for line in (folder/"dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    calibration = probability_diagnostics(records)
    views, _ = load_inputs(c, arm, smoke)
    pred = align_predictions(records, views["dev"])
    score = metrics([r["main_label"] for r in views["dev"]], pred)
    if score["confusion_matrix"] != result["primary_dev"]["confusion_matrix"] or abs(score["macro_f1"]-result["primary_dev"]["macro_f1"]) > 1e-12:
        raise ValueError("Saved metrics do not reproduce")
    work = read_json(workplace(seed)/"metadata.json")
    for key in ("initial_encoder_sha256","initial_model_sha256","initial_rng_sha256","parameters",
                "head_parameters","runtime","accumulation_normalization"):
        if work[key] != meta[key]:
            raise ValueError(f"Paired PAC mismatch: {key}")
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
    total = len(c["arms"]) if smoke else len(PLAN)
    data = {"complete": len(results)==total, "completed_runs": len(results), "total_runs": total,
        "smoke_only": smoke, "test_loaded": False, "summary": summary, "updated_at": now(),
        "interpretation": "ViHSD source DEV only; see DEV transfer report after all models are frozen"}
    write_json(ROOT/c["smoke_output_dir" if smoke else "output_dir"]/"suite_summary.json", data)


def queue(c, smoke=False):
    verify_lock(c)
    out, dest = ROOT/c["output_dir"], ROOT/c["smoke_output_dir" if smoke else "output_dir"]
    if not smoke:
        proof = read_json(ROOT/c["smoke_output_dir"]/"verified_smoke.json")
        if not proof["passed"] or proof["code_sha256"] != code_hashes() or proof["lock_sha256"] != sha256(out/"suite_lock.json"):
            raise ValueError("Matching fresh-process/recovery smoke required")
    guard = out/"active_queue.lock"
    if live_guard(guard) or live_guard(PRIOR/"active_queue.lock") or active_workers():
        raise RuntimeError("Another journal worker/queue is active")
    if guard.exists() and not live_guard(guard):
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
        free = resources(c)
        if free["disk_free_gib"] < 42 or free["ram_free_gib"] < 6:
            raise RuntimeError("Insufficient reserve for P25 checkpointing")
        remaining = min(c["max_attempt_seconds"], c["max_worker_seconds"]-ledger["charged_seconds"])
        if smoke:
            remaining = min(remaining, c["max_smoke_worker_seconds"]-ledger["smoke_seconds"])
        if remaining <= 0:
            raise RuntimeError("benchmark cumulative worker budget exhausted")
        slot = f"{arm}:{seed}"
        if not smoke and slot not in ledger["slots"]:
            if len(ledger["slots"]) >= c["max_full_runs"]:
                raise RuntimeError("Five full slots exhausted")
            ledger["slots"].append(slot)
        folder = run_folder(c, arm, seed, smoke, probe)
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", "-m", "src.train_matched_transfer", "--arm", arm, "--seed", str(seed),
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
                    raise RuntimeError("benchmark worker exceeded checkpoint grace period")
                time.sleep(2 if smoke else 5)
            code, child = child.returncode, None
        spent = time.monotonic()-start
        ledger["charged_seconds"] += spent
        if smoke:
            ledger["smoke_seconds"] += spent
        ledger["attempts"].append(dict(ledger["active"], seconds=spent, returncode=code))
        ledger["active"] = None
        write_json(ledger_path, ledger)
        if code not in (0,75):
            raise RuntimeError(f"benchmark worker failed ({code}): {folder/'console.log'}")
        return code

    try:
        if os.name=="nt":
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Cannot inhibit sleep during benchmark")
        summarize(c, results, smoke)
        jobs = [(arm, 42) for arm in c["arms"]] if smoke else PLAN
        for arm, seed in jobs:
            update(state="validating_inputs", current={"arm":arm,"seed":seed,"probe":"primary"}, child_pid=None)
            if not (run_folder(c,arm,seed,smoke)/"result.json").exists() and worker(arm,seed)==75:
                update(state="paused", child_pid=None)
                return
            result = validate_run(c,arm,seed,smoke)
            results.append(result)
            summarize(c,results,smoke)
            if not smoke:
                reclaim(run_folder(c,arm,seed), result["best_epoch"])
            if smoke and arm == PAC:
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
                "lock_sha256":sha256(out/"suite_lock.json"),"fresh_process_repeat_exact_social_pac":True,
                "interrupted_resume_exact_social_pac":True,"smoke_worker_seconds":ledger["smoke_seconds"],
                "peak_cuda_allocated_gib":max(r["peak_cuda_allocated_gib"] for r in results),
                "primary_run_seconds":{r["arm"]:r["elapsed_seconds"] for r in results},"test_loaded":False,"created_at":now()})
            for arm,seed in jobs:
                for probe in (("primary","repeat","recovery") if arm == PAC else ("primary",)):
                    reclaim(run_folder(c,arm,seed,True,probe), 1, smoke=True)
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


def status(c):
    out, smoke = ROOT/c["output_dir"], ROOT/c["smoke_output_dir"]
    folder = out if (out/"queue_state.json").exists() else smoke
    state = read_json(folder/"queue_state.json") if (folder/"queue_state.json").exists() else {"state":"not_started"}
    state["supervisor_alive"] = live_guard(out/"active_queue.lock")
    if state.get("current"):
        v = state["current"]
        path = run_folder(c,v["arm"],v["seed"],state["smoke_only"],v["probe"])/"progress.json"
        if path.exists():
            state["progress"] = read_json(path)
    if (folder/"suite_summary.json").exists():
        s = read_json(folder/"suite_summary.json")
        state.update(completed_runs=s["completed_runs"],total_runs=s["total_runs"])
    print(json.dumps(state, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preflight","stage","run","pause","resume","status"])
    action = parser.parse_args().action
    c = master_config()
    out = ROOT/c["output_dir"]
    out.mkdir(parents=True,exist_ok=True)
    if action == "status":
        if (out/"followup.json").exists():
            print(read_json(out/"followup.json"))
        return status(c)
    if action == "pause":
        (out/"STOP_REQUESTED").touch()
        print("Stop requested. Wait until paused before shutting down.")
        return
    if action in ("preflight","stage"):
        inputs = preflight(c)
        if action == "stage":
            if (out/"handoff.lock").exists() or (out/"suite_lock.json").exists():
                raise RuntimeError("Panel already staged or started")
            for p,h in code_hashes().items():
                inputs[str(ROOT/p)] = h
            for p in (MASTER,ROOT/c["protocol"],ROOT/"tools/wait_for_matched_transfer.py"):
                inputs[str(p)] = sha256(p)
            write_json(out/"pending_inputs.json",inputs)
        print("P25 CPU provenance, cohorts and smoke shapes verified; no GPU run")
        return
    if live_guard(PRIOR/"active_queue.lock") or live_guard(out/"active_queue.lock") or active_workers():
        raise RuntimeError("Other training is active")
    if (ROOT/"audits/matched_pac_v1/dev_analysis.json").exists():
        raise RuntimeError("Completed DEV panel; do not overwrite")
    if action == "resume":
        (out/"STOP_REQUESTED").unlink(missing_ok=True)
    if (out/"STOP_REQUESTED").exists():
        raise RuntimeError("Paused; explicit resume required")
    # DEV scoring runs in this process after the last isolated worker exits.
    os.environ.update(offline_env())
    resources(c)
    lock_after_review(c)
    if not (ROOT/c["smoke_output_dir"]/"verified_smoke.json").exists():
        queue(c,True)
        if read_json(ROOT/c["smoke_output_dir"]/"queue_state.json")["state"] != "complete":
            return
    if (out/"STOP_REQUESTED").exists():
        return
    queue(c,False)
    if read_json(out/"queue_state.json")["state"] == "complete" and not (out/"STOP_REQUESTED").exists():
        from tools.analyze_matched_transfer import analyze
        analyze(c)


if __name__ == "__main__":
    main()
