"""Three-fit KD queue: locked clones, train-only caches, exact smoke, finite budget."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.distillation import (MASTER, TEACHERS, cache_folder, check_reference_initialization,
    code_hashes, environment, master_config, offline_env, parent_config, parent_lock,
    resolved, run_folder, student_inputs, validate_cache, verify_lock)
from src.full_data_benchmark import run_folder as parent_folder
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.audit_common import ROOT, clone_file, read_json, sha256, write_json
from tools.run_full_data_benchmark import validate_run as validate_parent_run
from tools.run_reference_calibration import (active_workers, live_guard, nested_equal,
    now, probability_diagnostics, resources)


def prepare(c):
    out, data = ROOT / c["output_dir"], ROOT / c["data_dir"]
    if (out / "suite_lock.json").exists():
        verify_lock(c)
        print("Existing KD lock verified, no input rewritten", flush=True)
        return
    if data.exists():
        raise FileExistsError("Partial KD preparation exists; inspect instead of overwriting")
    if active_workers():
        raise RuntimeError("A journal GPU worker is active")
    available = resources(c)
    pc = parent_config()
    previous = parent_lock(pc)
    inputs = dict(previous["input_sha256"])
    for family in ("phobert", "xlmr"):
        source_bundle = ROOT / pc["data_dir"] / family / "bundle.json"
        bundle = read_json(source_bundle)
        if bundle["test_loaded"] or set(bundle["splits"]) != {"train", "dev"}:
            raise ValueError("Only eligible train/dev may be cloned")
        entries = {}
        for split, entry in bundle["splits"].items():
            source = ROOT / entry["path"]
            copied = clone_file(source, data / family / f"{split}.pt", ROOT)
            if copied["sha256"] != entry["sha256"]:
                raise ValueError("Source tensor changed before cloning")
            entries[split] = dict(entry, path=copied["path"])
            inputs[str(data / family / f"{split}.pt")] = copied["sha256"]
        path = data / family / "bundle.json"
        write_json(path, {"splits": entries, "test_loaded": False,
            "source_bundle": str(source_bundle), "source_bundle_sha256": sha256(source_bundle)})
        inputs[str(path)] = sha256(path)
    teachers = {}
    for seed in c["seeds"]:
        teachers[str(seed)] = {}
        for arm in TEACHERS:
            result = validate_parent_run(pc, arm, seed)
            folder = parent_folder(pc, arm, seed)
            path = folder / f'selected_epoch{result["best_epoch"]}.pt'
            teachers[str(seed)][arm] = {"path": str(path.relative_to(ROOT)),
                "sha256": result["selected_model_sha256"], "seed": seed,
                "best_epoch": result["best_epoch"], "selected_on": "official_dev",
                "runtime": read_json(folder / "metadata.json")["runtime"]}
            for name in (path.name, "metadata.json", "result.json", "history.json", "dev_predictions.jsonl"):
                inputs[str(folder / name)] = sha256(folder / name)
    validate_parent_run(pc, "phobert_linear", 42, True)
    old_smoke = parent_folder(pc, "phobert_linear", 42, True)
    for name in ("metadata.json", "result.json", "last_checkpoint.pt", "dev_predictions.jsonl"):
        inputs[str(old_smoke / name)] = sha256(old_smoke / name)
    for path in (MASTER, ROOT / c["protocol"], ROOT / pc["output_dir"] / "suite_lock.json"):
        inputs[str(path)] = sha256(path)
    lock = {"master": c, "input_sha256": inputs, "code_sha256": code_hashes(),
        "teachers": teachers, "environment": environment(), "resources": available,
        "created_at": now(), "test_loaded": False, "prior_test_text_audit_not_repeated": True,
        "baseline_reuse": "protocol16 same-seed PhoBERT-linear; runtime/init/zero-KD replay gates required"}
    write_json(out / "suite_lock.json", lock)
    verify_lock(c)
    print(json.dumps({"prepared": True, "resources": available, "max_full_student_fits": 3,
        "total_worker_budget_hours": 18, "new_test_scoring": False}), flush=True)


def validate_student(c, seed, smoke=False, probe="primary"):
    folder = run_folder(c, seed, smoke, probe)
    r, m = read_json(folder / "result.json"), read_json(folder / "metadata.json")
    expected = {"master_sha256": sha256(MASTER),
        "lock_sha256": sha256(ROOT / c["output_dir"] / "suite_lock.json"),
        "code_sha256": code_hashes(), "arm": "student_kd", "seed": seed,
        "smoke_only": smoke, "probe": probe, "test_loaded": False,
        "train_teacher_cache_sha256": {arm: sha256(cache_folder(c, arm, seed, smoke) / "train_logits.pt") for arm in TEACHERS}}
    if any(r.get(k) != v or m.get(k) != v for k, v in expected.items()):
        raise ValueError("Student identity/provenance differs")
    if (m["config"] != resolved(c, smoke) or m["environment"] != environment()
            or m["distillation"] != {"temperature": 2., "weight": 0. if probe == "zero_kd" else .5,
                "teacher_rule": c["teacher_rule"], "teacher_targets_train_only": True}
            or m["decoder"] != "argmax" or not m["two_stochastic_forwards"]):
        raise ValueError("Student recipe differs")
    check_reference_initialization(c, seed, m, smoke)
    history = read_json(folder / "history.json")
    if ([h["epoch"] for h in history] != list(range(1, resolved(c, smoke)["epochs"]+1))
            or r["epochs_completed"] != len(history)
            or r["updates_completed"] != len(history)*m["updates_per_epoch"]):
        raise ValueError("Student epoch/update budget incomplete")
    best = max(history, key=lambda h: h["primary_dev"]["macro_f1"])
    if best["epoch"] != r["best_epoch"] or best["primary_dev"] != r["primary_dev"]:
        raise ValueError("Student earliest-best selection differs")
    for path, key in ((folder/f'selected_epoch{r["best_epoch"]}.pt', "selected_model_sha256"),
                      (folder/"dev_predictions.jsonl", "dev_predictions_sha256")):
        if sha256(path) != r[key]:
            raise ValueError("Selected student artifact changed")
    records = [json.loads(line) for line in (folder / "dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    views, _ = student_inputs(c, seed, smoke)
    prediction = align_predictions(records, views["dev"])
    score = metrics([r["main_label"] for r in views["dev"]], prediction)
    if (score["confusion_matrix"] != r["primary_dev"]["confusion_matrix"]
            or abs(score["macro_f1"]-r["primary_dev"]["macro_f1"]) > 1e-12):
        raise ValueError("Saved student metrics do not reproduce")
    return dict(r, calibration=probability_diagnostics(records))


def compare_exact(left, right):
    a = torch.load(left / "last_checkpoint.pt", map_location="cpu", weights_only=True)
    b = torch.load(right / "last_checkpoint.pt", map_location="cpu", weights_only=True)
    for key in ("model", "optimizer", "scheduler", "scaler", "rng", "update", "epoch",
                "next_batch", "best", "best_epoch", "losses"):
        nested_equal(a[key], b[key])
    if len(a["history"]) != len(b["history"]):
        raise ValueError("Probe history lengths differ")
    for x, y in zip(a["history"], b["history"]):
        nested_equal({k: v for k, v in x.items() if k != "elapsed_seconds"},
                     {k: v for k, v in y.items() if k != "elapsed_seconds"})
    if ((left / "dev_predictions.jsonl").read_bytes() != (right / "dev_predictions.jsonl").read_bytes()
            or read_json(left / "result.json")["selected_model_state_sha256"]
            != read_json(right / "result.json")["selected_model_state_sha256"]):
        raise ValueError("Probe predictions/selected model differ")


def practical_screen(pairs):
    delta = [a["macro_f1"]-b["macro_f1"] for a, b in pairs]
    recall = [[a["per_class"][i]["recall"]-b["per_class"][i]["recall"] for a, b in pairs] for i in range(3)]
    checks = {"mean_macro_gain": statistics.mean(delta) >= .005,
        "wins": sum(d > 0 for d in delta) >= 2,
        "off_recall": statistics.mean(recall[1]) >= -.01,
        "hate_recall": statistics.mean(recall[2]) >= -.01,
        "clean_fpr": -statistics.mean(recall[0]) <= .005}
    return {"mean_delta": statistics.mean(delta), "by_seed_order": delta,
        "checks": checks, "passed": all(checks.values()), "not_significance": True}


def summarize(c, results):
    values = [r["primary_dev"]["macro_f1"] for r in results]
    report = {"complete": len(results) == 3, "completed_runs": len(results), "total_runs": 3,
        "mean_macro_f1": statistics.mean(values) if values else None,
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "by_seed": {str(r["seed"]): r for r in results}, "test_loaded": False,
        "interpretation": "Exploratory fixed conventional KD on reused DEV, not novel or final test",
        "updated_at": now()}
    if report["complete"]:
        pc = parent_config()
        pairs = [(r["primary_dev"], read_json(parent_folder(pc, "phobert_linear", r["seed"]) / "result.json")["primary_dev"])
                 for r in results]
        report["paired_screen_vs_protocol16_linear"] = practical_screen(pairs)
    write_json(ROOT / c["output_dir"] / "suite_summary.json", report)


def projection(c, ledger):
    """Conservative measured first-seed cache throughput plus old training time."""
    receipts = [read_json(cache_folder(c, arm, 42) / "receipt.json") for arm in TEACHERS]
    cache_per_seed = sum(r["elapsed_seconds"] for r in receipts)
    pc = parent_config()
    old_training = sum(read_json(parent_folder(pc, "phobert_linear", s) / "result.json")["elapsed_seconds"] for s in c["seeds"])
    projected = ledger["charged_seconds"] + 2*cache_per_seed*1.5 + old_training*1.35
    report = {"measured_seed42_cache_seconds": cache_per_seed,
        "training_reference_seconds": old_training, "cache_multiplier": 1.5,
        "student_training_multiplier": 1.35, "projected_total_worker_seconds": projected,
        "cap_seconds": c["max_worker_seconds"], "within_cap": projected <= c["max_worker_seconds"],
        "created_at": now(), "estimate_not_guarantee": True}
    write_json(ROOT / c["output_dir"] / "feasibility_projection.json", report)
    if not report["within_cap"]:
        raise RuntimeError("Measured projection exceeds18h; stop, no automatic budget extension")


def queue(c, smoke=False):
    verify_lock(c)
    out = ROOT / c["output_dir"]
    dest = ROOT / c["smoke_output_dir"] if smoke else out
    dest.mkdir(parents=True, exist_ok=True)
    if not smoke:
        proof = read_json(ROOT / c["smoke_output_dir"] / "verified_smoke.json")
        if (not proof["passed"] or proof["code_sha256"] != code_hashes()
                or proof["lock_sha256"] != sha256(out / "suite_lock.json")):
            raise ValueError("Matching exact KD/zero-KD smoke required")
    guard = out / "active_queue.lock"
    if live_guard(guard) or active_workers():
        raise RuntimeError("Another journal worker/queue is active")
    guard.unlink(missing_ok=True)
    with guard.open("x") as stream:
        json.dump({"pid": os.getpid(), "create_time": psutil.Process().create_time()}, stream)
    ledger_path = out / "budget_ledger.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {
        "charged_seconds": 0., "smoke_seconds": 0., "slots": [], "attempts": [], "active": None}
    if ledger["active"]:
        charged = ledger["active"]["seconds"] + 30
        ledger["charged_seconds"] += charged
        if ledger["active"]["smoke"]:
            ledger["smoke_seconds"] += charged
        ledger["attempts"].append(dict(ledger["active"], state="interrupted", charged_seconds=charged))
        ledger["active"] = None
        write_json(ledger_path, ledger)
    state = {"state": "starting", "pid": os.getpid(), "smoke_only": smoke,
             "test_loaded": False, "completed_runs": 0, "total_runs": 3}
    child, awake, results, worker_started = None, False, [], None

    def update(**values):
        state.update(values, updated_at=now())
        write_json(dest / "queue_state.json", state)

    def worker(kind, seed, arm=None, probe="primary", stop=False):
        nonlocal child, worker_started
        verify_lock(c)
        if (out / "STOP_REQUESTED").exists():
            return 75
        resources(c)
        remaining = min(c["max_attempt_seconds"], c["max_worker_seconds"]-ledger["charged_seconds"])
        if smoke:
            remaining = min(remaining, c["max_smoke_worker_seconds"]-ledger["smoke_seconds"])
        if remaining <= 0:
            raise RuntimeError("Distillation cumulative budget exhausted")
        if kind == "student" and not smoke and seed not in ledger["slots"]:
            if len(ledger["slots"]) >= c["max_full_runs"]:
                raise RuntimeError("Three full student slots exhausted")
            ledger["slots"].append(seed)
        folder = cache_folder(c, arm, seed, smoke) if kind == "cache" else run_folder(c, seed, smoke, probe)
        folder.mkdir(parents=True, exist_ok=True)
        module = "src.train_distillation_cache" if kind == "cache" else "src.train_distillation"
        cmd = [sys.executable, "-u", "-m", module, "--seed", str(seed), "--max-seconds", str(remaining)]
        if kind == "cache":
            cmd.extend(["--arm", arm])
        else:
            cmd.extend(["--probe", probe])
        if smoke:
            cmd.append("--smoke")
        if stop:
            cmd.extend(["--stop-after-update", "1"])
        ledger["active"] = {"kind": kind, "seed": seed, "arm": arm, "probe": probe,
            "smoke": smoke, "seconds": 0., "started_at": now()}
        write_json(ledger_path, ledger)
        start = worker_started = time.monotonic()
        with (folder / "console.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen(cmd, cwd=ROOT, env=offline_env(), stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            update(state="running", current={"kind": kind, "arm": arm, "seed": seed, "probe": probe}, child_pid=child.pid)
            while child.poll() is None:
                ledger["active"]["seconds"] = time.monotonic()-start
                write_json(ledger_path, ledger)
                if ledger["active"]["seconds"] > remaining+180:
                    raise RuntimeError("Worker exceeded checkpoint grace period")
                time.sleep(5)
            code, child = child.returncode, None
        spent = time.monotonic()-start
        ledger["charged_seconds"] += spent
        if smoke:
            ledger["smoke_seconds"] += spent
        ledger["attempts"].append(dict(ledger["active"], seconds=spent, returncode=code))
        ledger["active"] = None
        write_json(ledger_path, ledger)
        worker_started = None
        if ledger["charged_seconds"] > c["max_worker_seconds"]:
            raise RuntimeError("18h cumulative worker cap reached, including checkpoint grace")
        if smoke and ledger["smoke_seconds"] > c["max_smoke_worker_seconds"]:
            raise RuntimeError("One-hour smoke cap reached")
        if code not in (0, 75):
            raise RuntimeError(f"Distillation worker failed ({code}): {folder / 'console.log'}")
        return code

    try:
        if os.name == "nt":
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Could not prevent idle sleep for this queue")
        for seed in ([42] if smoke else c["seeds"]):
            for arm in TEACHERS:
                update(state="validating_inputs", current={"kind": "cache", "arm": arm, "seed": seed}, child_pid=None)
                folder = cache_folder(c, arm, seed, smoke)
                if not (folder / "receipt.json").exists() and worker("cache", seed, arm) == 75:
                    update(state="paused", child_pid=None)
                    return
                validate_cache(c, arm, seed, smoke)
            if not smoke and seed == 42 and not (out / "feasibility_projection.json").exists():
                projection(c, ledger)
            for probe in (["primary", "repeat", "recovery", "zero_kd"] if smoke else ["primary"]):
                folder = run_folder(c, seed, smoke, probe)
                if not (folder / "result.json").exists():
                    if smoke and probe == "recovery" and not (folder / "last_checkpoint.pt").exists():
                        if worker("student", seed, probe=probe, stop=True) != 75:
                            raise ValueError("Recovery probe did not checkpoint-pause")
                    if worker("student", seed, probe=probe) == 75:
                        update(state="paused", child_pid=None)
                        return
                result = validate_student(c, seed, smoke, probe)
                if smoke and probe in ("repeat", "recovery"):
                    compare_exact(run_folder(c, seed, True), folder)
                if smoke and probe == "zero_kd":
                    compare_exact(parent_folder(parent_config(), "phobert_linear", seed, True), folder)
                if probe == "primary":
                    results.append(result)
                    if not smoke:
                        summarize(c, results)
                    update(completed_runs=len(results), child_pid=None)
        verify_lock(c)
        if smoke:
            if ledger["smoke_seconds"] > c["max_smoke_worker_seconds"]:
                raise RuntimeError("Smoke budget exceeded")
            write_json(dest / "verified_smoke.json", {"passed": True,
                "fresh_process_repeat_exact": True, "optimizer_boundary_resume_exact": True,
                "zero_kd_matches_protocol16_exact": True, "teacher_caches_train_only": True,
                "code_sha256": code_hashes(), "lock_sha256": sha256(out / "suite_lock.json"),
                "smoke_worker_seconds": ledger["smoke_seconds"], "test_loaded": False, "created_at": now()})
        update(state="complete", current=None, child_pid=None)
    except BaseException as error:
        if child is not None and child.poll() is None:
            (out / "STOP_REQUESTED").touch()
            try:
                child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                process = psutil.Process(child.pid)
                for sub in process.children(recursive=True):
                    sub.terminate()
                process.terminate()
                child.wait(timeout=30)
        if ledger["active"]:
            spent = max(ledger["active"]["seconds"],
                        time.monotonic()-worker_started if worker_started is not None else 0.)
            ledger["charged_seconds"] += spent
            if smoke:
                ledger["smoke_seconds"] += spent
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
    smoke_path = ROOT / c["smoke_output_dir"] / "queue_state.json"
    path = out / "queue_state.json"
    state = (read_json(path) if path.exists() else read_json(smoke_path)
             if smoke_path.exists() else {"state": "not_started"})
    state["supervisor_alive"] = live_guard(out / "active_queue.lock")
    current = state.get("current")
    if current:
        folder = (cache_folder(c, current["arm"], current["seed"], state.get("smoke_only", False))
                  if current["kind"] == "cache" else run_folder(c, current["seed"],
                  state.get("smoke_only", False), probe=current.get("probe", "primary")))
        if (folder / "progress.json").exists():
            state["progress"] = read_json(folder / "progress.json")
    if (out / "budget_ledger.json").exists():
        ledger = read_json(out / "budget_ledger.json")
        state["worker_hours_charged"] = (ledger["charged_seconds"] + (ledger["active"] or {}).get("seconds", 0))/3600
        state["worker_hour_cap"] = 18
    if (out / "suite_summary.json").exists():
        summary = read_json(out / "suite_summary.json")
        state.update(completed_runs=summary["completed_runs"], total_runs=summary["total_runs"])
    print(json.dumps(state, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "smoke", "full", "launch", "resume", "pause", "status"])
    a = p.parse_args()
    c = master_config()
    out = ROOT / c["output_dir"]
    if a.action == "prepare":
        prepare(c)
    elif a.action == "status":
        status(c)
    elif a.action == "pause":
        (out / "STOP_REQUESTED").touch()
        print("Pause requested; wait for state=paused before shutdown")
    elif a.action in ("launch", "resume"):
        verify_lock(c)
        if live_guard(out / "active_queue.lock") or active_workers():
            raise RuntimeError("Another queue/worker is active")
        proof = read_json(ROOT / c["smoke_output_dir"] / "verified_smoke.json")
        if (not proof["passed"] or proof["code_sha256"] != code_hashes()
                or proof["lock_sha256"] != sha256(out / "suite_lock.json")):
            raise ValueError("Matching exact smoke required")
        if a.action == "resume":
            (out / "STOP_REQUESTED").unlink(missing_ok=True)
        if (out / "STOP_REQUESTED").exists():
            raise RuntimeError("Paused; explicit resume required")
        with (out / "supervisor.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen([sys.executable, "-u", "-m", "tools.run_distillation", "full"],
                cwd=ROOT, env=offline_env(), stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        write_json(out / "launcher.json", {"pid": child.pid, "created_at": now()})
        print(json.dumps({"launched_pid": child.pid, "log": str(out / "supervisor.log")}))
    else:
        queue(c, smoke=a.action == "smoke")


if __name__ == "__main__":
    main()
