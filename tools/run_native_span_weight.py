"""One-factor native span-weight queue; reuse frozen trainer and validators."""
from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train_vicorpreviews import code_hashes
from src.vicorpreviews_data import load_native_tensors, read_native_views, validate_config
from tools.audit_common import ROOT, read_json, sha256, within, write_json
from tools.prepare_content_controls import immutable_json
from tools.run_aux_ablation import PACKAGES, effective_config
from tools.run_vicorpreviews_native import now, validate_run

MASTER = ROOT / "configs/native_span_weight_v1.json"
ADMIN = {"experiment_id", "output_dir", "smoke_output_dir"}
PAIR_FIELDS = ("initial_model_state_sha256", "subset_fingerprints", "parameters",
               "trainable_parameters", "class_counts_train_only", "code_sha256",
               "environment", "alignment", "updates_per_epoch")
OWN_FILES = ("tools/run_native_span_weight.py", "tools/start_native_span_weight.ps1",
             "tests/test_native_span_weight.py", "tools/run_vicorpreviews_native.py",
             "tools/run_aux_ablation.py", "tools/prepare_content_controls.py",
             "tools/analyze_aux_ablation.py")


def validate_intervention(base, config):
    validate_config(config)
    changes = {key for key in base.keys() | config.keys() if base.get(key) != config.get(key)}
    if (changes - ADMIN != {"span_positive_weight_cap"}
            or base["span_positive_weight_cap"] != 10.0
            or config["span_positive_weight_cap"] != 1.0
            or config["span_loss_weight"] != 0.1):
        raise ValueError("Only the declared cap10-to-cap1 intervention is allowed")


def compare_metadata(reference, candidate):
    if any(reference[key] != candidate[key] for key in PAIR_FIELDS):
        raise ValueError("Paired initialization/data/graph/runtime mismatch")
    train = reference["alignment"]["train"]
    reference_weight = min(10.0, train["negative_span_tokens"] / max(1, train["positive_span_tokens"]))
    if (candidate["span_positive_weight_train_only"] != 1.0
            or reference["span_positive_weight_train_only"] != reference_weight
            or candidate["target_annotations_available"] or candidate["test_loaded"]):
        raise ValueError("Declared span weight / absent targets / test lock violated")


def verify_hashes(hashes):
    for filename, expected in hashes.items():
        if sha256(Path(filename)) != expected:
            raise ValueError(f"Frozen input changed: {filename}")


def resolve_recorded_sources(hashes, receipt):
    verified, relocations = dict(hashes), {}
    clones = {entry["source"]: entry for entry in receipt["files"].values()}
    for filename, expected in hashes.items():
        if Path(filename).exists():
            continue
        entry = clones.get(filename)
        if entry is None or entry["sha256"] != expected:
            raise ValueError(f"Missing input without a matching historical receipt: {filename}")
        snapshot = within(ROOT / "data/raw", ROOT / entry["path"])
        if hashes.get(str(snapshot)) != expected or sha256(snapshot) != expected:
            raise ValueError("Recorded raw snapshot does not match the original source hash")
        verified.pop(filename)
        relocations[filename] = {"snapshot": str(snapshot), "sha256": expected,
                                 "reason": "Original receipt path unavailable; identical recorded raw snapshot retained"}
    return verified, relocations


def paths(master):
    out = within(ROOT / "experiments", ROOT / master["output_dir"])
    return out, out / "resolved_config.json"


def prepare_lock(master):
    if (master["seeds"] != [42, 2024, 3407] or master["max_new_full_runs"] != 3
            or master["test_evaluation_allowed"] or master["span_positive_weight_cap"] != 1
            or master["span_loss_weight"] != 0.1
            or master["max_worker_seconds_including_smoke"] != 43200
            or master["reference_dir"] != "experiments/vicorpreviews_native_v1"
            or master["reference_smoke_dir"] != "experiments/vicorpreviews_native_smoke_v1"
            or master["output_dir"] != "experiments/native_span_weight_v1"
            or master["smoke_output_dir"] != "experiments/native_span_weight_smoke_v1"):
        raise ValueError("Frozen intervention scope changed")
    out, config_path = paths(master)
    ref = ROOT / master["reference_dir"]
    old_lock = read_json(ref / "suite_lock.json")
    if old_lock["test_loaded"]:
        raise ValueError("Reference lock used test")
    receipt_path = ROOT / "audits/vicorpreviews_20261011/source_manifest.json"
    hashes, relocations = resolve_recorded_sources(old_lock["input_sha256"], read_json(receipt_path))
    verify_hashes(hashes)
    expected = old_lock["expected"]
    if (code_hashes() != expected["code_sha256"]
            or {p: importlib.metadata.version(p) for p in PACKAGES} != expected["environment"]):
        raise ValueError("Historical code/runtime changed")
    base_path = ref / "resolved_configs/ms.json"
    base = read_json(base_path)
    config = dict(base, experiment_id=master["experiment_id"],
                  output_dir=master["output_dir"] + "/ms_w1",
                  smoke_output_dir=master["smoke_output_dir"] + "/ms_w1",
                  span_positive_weight_cap=1.0)
    validate_intervention(base, config)
    immutable_json(config_path, config)
    files = [MASTER, ROOT / master["protocol"], ref / "suite_lock.json", config_path,
             receipt_path, *[ROOT / p for p in OWN_FILES]]
    for arm in ("m0", "ms"):
        ref_config_path = ref / f"resolved_configs/{arm}.json"
        ref_config = read_json(ref_config_path)
        for seed in master["seeds"]:
            folder = ref / arm / f"multitask_seed{seed}"
            validate_run(folder, ref_config_path, ref_config, seed, False, expected)
            files.extend(folder / name for name in ("metadata.json", "result.json", "history.json",
                         "best_model.pt", "dev_predictions.jsonl", "span_dev_predictions.jsonl"))
    smoke_ref = ROOT / master["reference_smoke_dir"] / "ms/multitask_seed42"
    validate_run(smoke_ref, base_path, base, 42, True, expected)
    files.extend(smoke_ref / name for name in ("metadata.json", "result.json", "history.json",
                 "best_model.pt", "dev_predictions.jsonl", "span_dev_predictions.jsonl"))
    hashes.update({str(p): sha256(p) for p in files})
    lock = {"master": master, "config_sha256": sha256(config_path), "input_sha256": hashes,
            "original_source_paths_unavailable": relocations,
            "expected": expected, "test_loaded": False}
    immutable_json(out / "suite_lock.json", lock)
    return config, config_path, lock


def load_lock(master):
    out, config_path = paths(master)
    lock = read_json(out / "suite_lock.json")
    if lock["master"] != master or lock["test_loaded"]:
        raise ValueError("Scope changed after preflight")
    verify_hashes(lock["input_sha256"])
    for filename, relocation in lock["original_source_paths_unavailable"].items():
        if Path(filename).exists() and sha256(Path(filename)) != relocation["sha256"]:
            raise ValueError("Original source reappeared with different bytes")
    if {p: importlib.metadata.version(p) for p in PACKAGES} != lock["expected"]["environment"]:
        raise ValueError("Core runtime changed after preflight")
    return read_json(config_path), config_path, lock


def resources(config):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    free = {"gpu_gib": torch.cuda.mem_get_info()[0] / 1024**3,
            "disk_gib": shutil.disk_usage(ROOT).free / 1024**3,
            "ram_gib": psutil.virtual_memory().available / 1024**3}
    if (free["gpu_gib"] < config["min_free_gpu_gib"]
            or free["disk_gib"] < config["min_free_disk_gib"] or free["ram_gib"] < 3):
        raise RuntimeError(f"Resources below locked minimum: {free}")
    return free


def preflight(master):
    config, _, lock = prepare_lock(master)
    free = resources(config)
    audits = {}
    for smoke in (False, True):
        effective = effective_config(config, smoke)
        views, fingerprints, _ = read_native_views(effective)
        datasets, audit = load_native_tensors(views, fingerprints, effective)
        if (audit["train"]["target_annotation_rows"] or not audit["train"]["positive_span_tokens"]
                or audit["train"]["negative_span_tokens"] < audit["train"]["positive_span_tokens"]
                or not all(torch.bincount(datasets["train"].values["main_labels"], minlength=3) > 0)):
            raise ValueError("Native span/label census failed")
        if not smoke and [len(views[k]) for k in ("train", "dev")] != [16913, 2120]:
            raise ValueError("Full native row counts changed")
        audits["smoke" if smoke else "full"] = audit
    out, _ = paths(master)
    write_json(out / "readiness.json", {"lock_sha256": sha256(out / "suite_lock.json"),
               "resources": free, "alignment": audits, "created_at": now(), "test_loaded": False})
    print(json.dumps({"preflight": "passed", "resources": free, "test_loaded": False}), flush=True)


def flatten(result, span_file):
    primary, span = result["primary_dev"], result["native_span_dev"]
    values = {key: primary[key] for key in ("macro_f1", "accuracy")}
    for i, name in enumerate(("clean", "offensive", "hate")):
        values.update({f"{name}_{key}": primary["per_class"][i][key] for key in ("precision", "recall", "f1")})
    values["clean_fpr"] = 1 - values["clean_recall"]
    values.update(result["error_counts"])
    for key in ("positive_gold_mean_character_f1", "empty_gold_false_positive_rate", "positive_gold_any_prediction_recall"):
        if span[key] is not None:
            values[f"span_{key}"] = span[key]
    rows = [json.loads(line) for line in span_file.read_text(encoding="utf-8").splitlines()]
    positive = [r for r in rows if r["gold_raw_indices"] and r["predicted_raw_indices"] is not None]
    if positive:
        sets = [(set(r["gold_raw_indices"]), set(r["predicted_raw_indices"])) for r in positive]
        values.update(span_positive_mean_precision=statistics.mean(len(g & p) / len(p) if p else 0 for g, p in sets),
                      span_positive_mean_recall=statistics.mean(len(g & p) / len(g) for g, p in sets),
                      span_positive_mean_length_ratio=statistics.mean(len(p) / len(g) for g, p in sets))
    return values


def aggregate(runs):
    keys = sorted(set.intersection(*(set(r) for r in runs.values()))) if runs else []
    return {key: {"by_seed": {seed: r[key] for seed, r in runs.items()},
                  "mean": statistics.mean(r[key] for r in runs.values()),
                  "sample_sd": statistics.stdev(r[key] for r in runs.values()) if len(runs) > 1 else None}
            for key in keys}


def compare_results(candidate, reference, seeds):
    shared = [str(seed) for seed in seeds if str(seed) in candidate and str(seed) in reference]
    deltas = {seed: {k: candidate[seed][k] - reference[seed][k]
                     for k in candidate[seed].keys() & reference[seed].keys()} for seed in shared}
    result = {"paired_seeds": shared, "complete": len(shared) == len(seeds),
              "metrics": aggregate(deltas), "decision": "pending_all_three_seeds"}
    if result["complete"]:
        mean = lambda key: result["metrics"][key]["mean"]
        checks = {"macro_gain_at_least_0_005": mean("macro_f1") >= 0.005,
                  "paired_wins_at_least_two": sum(d["macro_f1"] > 0 for d in deltas.values()) >= 2,
                  "offensive_recall_guard": mean("offensive_recall") >= -0.01,
                  "hate_recall_guard": mean("hate_recall") >= -0.01,
                  "clean_fpr_guard": mean("clean_fpr") <= 0.005}
        result.update(classification_screen=checks, decision="screen_pass" if all(checks.values()) else "screen_not_met")
    return result


def write_summary(master, destination, outcomes, lock, smoke):
    runs = {}
    for seed in ([42] if smoke else master["seeds"]):
        for name, folder in (
            ("ms_w1", destination / "ms_w1" / f"multitask_seed{seed}"),
            ("ms_w10", ROOT / master["reference_smoke_dir" if smoke else "reference_dir"] / "ms" / f"multitask_seed{seed}"),
            ("m0", ROOT / master["reference_smoke_dir" if smoke else "reference_dir"] / "m0" / f"multitask_seed{seed}")):
            if smoke and name == "m0":
                continue
            if name == "ms_w1" and seed not in outcomes:
                continue
            result = read_json(folder / "result.json")
            runs.setdefault(name, {})[str(seed)] = flatten(result, folder / "span_dev_predictions.jsonl")
    candidate = runs.get("ms_w1", {})
    payload = {"experiment_id": master["experiment_id"], "lock_sha256": sha256(paths(master)[0] / "suite_lock.json"),
               "completed_new_runs": len(outcomes), "total_new_runs": 1 if smoke else 3,
               "complete": len(outcomes) == (1 if smoke else 3), "smoke_only": smoke,
               "test_loaded": False, "paired_initialization_verified": bool(outcomes),
               "summary": {arm: aggregate(values) for arm, values in runs.items()},
               "updated_at": now(), "scope": "Smoke compatibility only" if smoke else "Exploratory native dev, selected on dev"}
    if not smoke:
        payload["comparisons"] = {"w1_minus_" + arm: compare_results(candidate, runs[arm], master["seeds"])
                                  for arm in ("ms_w10", "m0")}
    write_json(destination / "suite_summary.json", payload)
    lines = ["# Native Span Weight V1", "", f"Validated new runs: {len(outcomes)}/{payload['total_new_runs']}.",
             "Smoke only." if smoke else "Dev-selected exploratory results; no test evaluation.", "",
             "| Arm | Completed seeds | Macro-F1 mean +/- sample SD | OFF recall | HATE recall | Span F1 (+gold) | Empty-gold FPR |",
             "|---|---|---|---|---|---|---|"]
    for arm, values in payload["summary"].items():
        mf = values["macro_f1"]
        sd = f"{mf['sample_sd']:.4f}" if mf["sample_sd"] is not None else "NA"
        selected = ("offensive_recall", "hate_recall", "span_positive_gold_mean_character_f1", "span_empty_gold_false_positive_rate")
        lines.append(f"| {arm} | {','.join(mf['by_seed'])} | {mf['mean']:.4f} +/- {sd} | " +
                     " | ".join(f"{values[k]['mean']:.4f}" if k in values else "NA" for k in selected) + " |")
    lines.extend(["", "Reference rows reuse historical runs; partial candidate/reference means are not matched contrasts.",
                  "Use the paired common-seed deltas in suite_summary.json; wait for all three seeds.",
                  "M0 span head is unsupervised. Screening is not statistical significance or final selection."])
    if payload["complete"] and not smoke:
        for name, contrast in payload["comparisons"].items():
            lines.append(f"\n{name}: {contrast['decision']}; mean Macro-F1 delta {contrast['metrics']['macro_f1']['mean']:+.6f}.")
    (destination / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def recover_budget(ledger, current_time):
    active = ledger.get("active")
    if active:
        elapsed = max(active["seconds"], current_time - active["started_unix"])
        ledger["charged_seconds"] += elapsed
        ledger["attempts"].append(dict(active, seconds=elapsed, state="interrupted_conservative_charge"))
        ledger["active"] = None


def require_budget(ledger, limit):
    if ledger["charged_seconds"] >= limit:
        raise RuntimeError("Locked worker-time budget exhausted; do not automatically extend")


def other_workers():
    markers = ("src.train", "run_native_span_weight.py", "run_vicorpreviews_native.py", "run_full.py",
               "run_aux_ablation.py", "run_content_controls.py", "run_pilot.py", "diagnose_native_gradients.py",
               "evaluate_native_aux_dev.py")
    ancestors = {p.pid for p in psutil.Process().parents()} | {os.getpid()}
    found = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.pid not in ancestors and "python" in (proc.info["name"] or "").lower():
                cmd = " ".join(proc.info["cmdline"] or [])
                if any(marker in cmd for marker in markers):
                    found.append(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def stop_worker(child):
    # Windows venv launchers can own a second Python process running the trainer.
    try:
        descendants = psutil.Process(child.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    for proc in reversed(descendants):
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(descendants, timeout=5)
    for proc in alive:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    if child.poll() is None:
        child.terminate()
    child.wait(timeout=30)


def queue(master, smoke):
    if other_workers():
        raise RuntimeError("Another journal GPU worker/queue is active")
    config, config_path, lock = load_lock(master)
    out, _ = paths(master)
    lock_hash = sha256(out / "suite_lock.json")
    if read_json(out / "readiness.json")["lock_sha256"] != lock_hash:
        raise ValueError("Matching preflight is missing")
    if not smoke:
        checked = read_json(ROOT / master["smoke_output_dir"] / "suite_summary.json")
        if not (checked["complete"] and checked["smoke_only"] and checked["paired_initialization_verified"]
                and checked["lock_sha256"] == lock_hash and not checked["test_loaded"]):
            raise ValueError("Matching smoke has not passed")
    destination = ROOT / master["smoke_output_dir" if smoke else "output_dir"]
    destination.mkdir(parents=True, exist_ok=True)
    guard = out / "active_queue.lock"
    if guard.exists():
        if psutil.pid_exists(read_json(guard)["pid"]):
            raise RuntimeError("Active queue or reused PID")
        guard.unlink()
    with guard.open("x") as stream:
        json.dump({"pid": os.getpid(), "created_at": now()}, stream)
    budget_path = out / "budget_ledger.json"
    ledger = read_json(budget_path) if budget_path.exists() else {"charged_seconds": 0.0, "attempts": [], "active": None, "full_seeds_started": []}
    recover_budget(ledger, time.time())
    write_json(budget_path, ledger)
    outcomes, child, awake, current = [], None, False, None
    state = {"state": "starting", "pid": os.getpid(), "completed_new_runs": 0,
             "total_new_runs": 1 if smoke else 3, "smoke_only": smoke, "test_loaded": False}

    def save_state(**changes):
        state.update(changes, updated_at=now(), preventing_system_sleep=awake)
        write_json(destination / "queue_state.json", state)

    try:
        if os.name == "nt" and master["prevent_sleep_while_running"]:
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Could not prevent automatic sleep")
        write_summary(master, destination, outcomes, lock, smoke)
        for seed in ([42] if smoke else master["seeds"]):
            current = {"arm": "ms_w1", "seed": seed}
            save_state(state="validating_inputs", current=current, child_pid=None)
            load_lock(master)
            if (out / "STOP_REQUESTED").exists():
                raise RuntimeError("STOP_REQUESTED: resume explicitly from the saved checkpoint")
            folder = destination / "ms_w1" / f"multitask_seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            ref_folder = ROOT / master["reference_smoke_dir" if smoke else "reference_dir"] / "ms" / f"multitask_seed{seed}"
            reference_meta = read_json(ref_folder / "metadata.json")
            if not (folder / "result.json").exists():
                resources(config)
                require_budget(ledger, master["max_worker_seconds_including_smoke"])
                if not smoke and seed not in ledger["full_seeds_started"]:
                    if len(ledger["full_seeds_started"]) >= master["max_new_full_runs"]:
                        raise RuntimeError("Full-run budget exhausted")
                    ledger["full_seeds_started"].append(seed)
                command = [sys.executable, "-u", "-m", "src.train_vicorpreviews", "--config", str(config_path), "--seed", str(seed)]
                if smoke:
                    command.append("--smoke")
                env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                           HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
                started = time.monotonic()
                ledger["active"] = {"seed": seed, "smoke": smoke, "started_unix": time.time(), "seconds": 0.0}
                write_json(budget_path, ledger)
                with (folder / "console.log").open("a", encoding="utf-8") as log:
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    save_state(state="running", child_pid=child.pid)
                    metadata_checked = False
                    while child.poll() is None:
                        elapsed = time.monotonic() - started
                        ledger["active"]["seconds"] = elapsed
                        write_json(budget_path, ledger)
                        save_state(worker_seconds=elapsed, charged_worker_seconds=ledger["charged_seconds"] + elapsed)
                        if (out / "STOP_REQUESTED").exists():
                            raise RuntimeError("STOP_REQUESTED: active run can resume at last saved checkpoint")
                        if ledger["charged_seconds"] + elapsed >= master["max_worker_seconds_including_smoke"]:
                            raise RuntimeError("Locked worker-time budget exhausted")
                        if not metadata_checked and (folder / "metadata.json").exists():
                            compare_metadata(reference_meta, read_json(folder / "metadata.json"))
                            metadata_checked = True
                        time.sleep(5)
                    returncode = child.returncode
                    child = None
                elapsed = time.monotonic() - started
                ledger["attempts"].append(dict(ledger["active"], seconds=elapsed, state="exited", returncode=returncode))
                ledger["charged_seconds"] += elapsed
                ledger["active"] = None
                write_json(budget_path, ledger)
                if returncode:
                    raise RuntimeError(f"Worker failed for seed {seed}: {returncode}; see console.log")
            save_state(state="validating_run", child_pid=None)
            metadata, _ = validate_run(folder, config_path, config, seed, smoke, lock["expected"])
            compare_metadata(reference_meta, metadata)
            load_lock(master)
            outcomes.append(seed)
            write_summary(master, destination, outcomes, lock, smoke)
            save_state(completed_new_runs=len(outcomes))
        save_state(state="complete", current=None)
    except BaseException as error:
        if child is not None and child.poll() is None:
            stop_worker(child)
        if ledger.get("active"):
            elapsed = max(ledger["active"]["seconds"], time.time() - ledger["active"]["started_unix"])
            ledger["attempts"].append(dict(ledger["active"], seconds=elapsed, state="failed", error=str(error)))
            ledger["charged_seconds"] += elapsed
            ledger["active"] = None
            write_json(budget_path, ledger)
        save_state(state="failed", error=str(error), current=current, child_pid=None)
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            awake = False
        save_state()
        guard.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--preflight", action="store_true")
    phase.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    master = read_json(MASTER)
    preflight(master) if args.preflight else queue(master, args.smoke)


if __name__ == "__main__":
    main()
