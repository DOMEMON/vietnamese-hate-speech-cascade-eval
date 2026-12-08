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
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.content_data import bundle_for, load_control_views
from src.train import read_views
from src.train_content import content_code_hashes
from tools.audit_common import ROOT, read_json, sha256, within, write_json
from tools.prepare_content_controls import immutable_json
from tools.run_aux_ablation import PACKAGES, check_run, effective_config

MASTER = ROOT / "configs/content_controls_v1.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_lock(master):
    if master["test_evaluation_allowed"] or master["seeds"] != [42, 2024, 3407] or master["arms"] != ["tperm", "srand"]:
        raise ValueError("Declared scope changed")
    analysis_path = ROOT / master["reference_analysis"]
    analysis = read_json(analysis_path)
    hashes = dict(analysis["provenance"]["input_sha256"])
    for name, expected in hashes.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Reference input changed: {name}")
    config_paths = {arm: ROOT / master["output_dir"] / "resolved_configs" / f"{arm}.json" for arm in ("bridge", *master["arms"])}
    configs = {arm: read_json(path) for arm, path in config_paths.items()}
    bundle = bundle_for(configs["bridge"])
    files = [MASTER, analysis_path, ROOT / master["protocol"], ROOT / master["data_dir"] / "manifest.json",
             ROOT / configs["bridge"]["content_bundle"], Path(__file__),
             ROOT / "tools/prepare_content_controls.py", *config_paths.values()]
    files.extend(ROOT / name for name in content_code_hashes())
    manifest = read_json(ROOT / master["data_dir"] / "manifest.json")
    for entry in manifest["files"].values():
        path = ROOT / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError("Cloned view changed")
        files.append(path)
    for arm in bundle["tensors"].values():
        for entry in arm.values():
            path = ROOT / entry["path"]
            if sha256(path) != entry["sha256"]:
                raise ValueError("Controlled tensor changed")
            files.append(path)
    old_smoke = ROOT / "experiments/aux_ablation_smoke_v1/mts/multitask_seed42"
    files.extend(old_smoke / name for name in ("metadata.json", "result.json", "history.json", "dev_predictions.jsonl", "best_model.pt"))
    hashes.update({str(path.relative_to(ROOT)): sha256(path) for path in files})
    old_lock = read_json(ROOT / "experiments/aux_ablation_v1/suite_lock.json")
    environment = {name: importlib.metadata.version(name) for name in PACKAGES}
    if environment != old_lock["environment"]:
        raise ValueError("Training environment changed")
    base = read_json(ROOT / master["base_config"])
    if sha256(ROOT / master["base_config"]) != master["base_config_sha256"]:
        raise ValueError("Base configuration changed")
    ignored = {"experiment_id", "variants", "data_dir", "output_dir", "smoke_output_dir",
               "content_arm", "content_bundle", "content_bundle_sha256"}
    normalize = lambda value: {key: item for key, item in value.items() if key not in ignored}
    for arm, config in configs.items():
        if normalize(config) != normalize(base) or config["content_arm"] != arm:
            raise ValueError("Training hyperparameters changed")
        bundle_for(config)
    views, fingerprints, data_hash = read_views(configs["bridge"])
    if fingerprints != old_lock["subset_fingerprints"]:
        raise ValueError("Copied row IDs differ from matched factorial")
    expected = {"code_sha256": content_code_hashes(), "environment": environment,
                "data_manifest_sha256": data_hash, "subset_fingerprints": fingerprints,
                "parameters": old_lock["parameters"], "trainable_parameters": old_lock["trainable_parameters"]}
    lock = {"experiment_id": master["experiment_id"], "input_sha256": hashes,
            "config_sha256": sha256(MASTER), "master": master, "expected": expected,
            "test_loaded": False, "reference_arms": ["m0", "mt", "ms", "mts"]}
    immutable_json(ROOT / master["output_dir"] / "suite_lock.json", lock)
    return configs, config_paths, lock


def preflight(master):
    configs, _, lock = verify_lock(master)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    free_gpu = torch.cuda.mem_get_info()[0] / 1024**3
    free_disk = shutil.disk_usage(ROOT).free / 1024**3
    if free_gpu < configs["bridge"]["min_free_gpu_gib"] or free_disk < configs["bridge"]["min_free_disk_gib"]:
        raise RuntimeError("GPU/disk resource minimum not met")
    for arm, config in configs.items():
        views, fingerprints, _ = read_views(config)
        datasets, audits = load_control_views(views, fingerprints, config)
        if len(datasets["train"]) != 17283 or len(datasets["dev"]) != 2390:
            raise ValueError("Unexpected full-data sizes")
        if not audits["train"]["positive_span_tokens"] or not audits["train"]["target_annotation_rows"]:
            raise ValueError("Auxiliary annotation missing")
    report = {"lock": lock, "free_gpu_gib": free_gpu, "free_disk_gib": free_disk,
              "test_loaded": False, "created_at": now()}
    write_json(ROOT / master["readiness_path"], report)
    print(json.dumps({"preflight": "passed", "free_gpu_gib": free_gpu, "free_disk_gib": free_disk, "test_loaded": False}), flush=True)


def bridge_equivalence(master):
    old = ROOT / "experiments/aux_ablation_smoke_v1/mts/multitask_seed42"
    new = ROOT / master["smoke_output_dir"] / "bridge/multitask_seed42"
    a, b = read_json(old / "result.json"), read_json(new / "result.json")
    fields = ("primary_dev", "target_dev", "span_dev", "best_epoch", "updates_completed", "dev_predictions_sha256")
    if any(a[field] != b[field] for field in fields):
        raise ValueError("Original-label bridge does not reproduce historical smoke")
    old_history, new_history = read_json(old / "history.json"), read_json(new / "history.json")
    if len(old_history) != len(new_history) or any(x["mean_training_loss"] != y["mean_training_loss"] for x, y in zip(old_history, new_history)):
        raise ValueError("Bridge loss history differs")
    old_weights = torch.load(old / "best_model.pt", map_location="cpu", weights_only=True)
    new_weights = torch.load(new / "best_model.pt", map_location="cpu", weights_only=True)
    if old_weights.keys() != new_weights.keys() or any(not torch.equal(value, new_weights[key]) for key, value in old_weights.items()):
        raise ValueError("Bridge learned parameters differ")
    return {"identical_predictions": True, "identical_scores": True, "identical_training_loss": True,
            "identical_selected_parameters": True, "test_loaded": False}


def summarize(outcomes, master, lock, smoke, bridge=None):
    summaries = []
    for arm in dict.fromkeys(row["arm"] for row in outcomes):
        runs = sorted((row for row in outcomes if row["arm"] == arm), key=lambda value: value["seed"])
        scores = {"macro_f1": {}, "accuracy": {}}
        for run in runs:
            result = run["result"]["primary_dev"]
            seed = str(run["seed"])
            for key in scores:
                if key in result:
                    scores[key][seed] = result[key]
            for label, name in enumerate(("clean", "offensive", "hate")):
                for metric in ("precision", "recall", "f1"):
                    scores.setdefault(f"{name}_{metric}", {})[seed] = result["per_class"][label][metric]
        summaries.append({"arm": arm, "runs": len(runs), "metrics": {
            name: {"by_seed": values, "mean": statistics.mean(values.values()),
                   "sample_sd": statistics.stdev(values.values()) if len(values) > 1 else None}
            for name, values in scores.items()}})
    by_key = {(row["arm"], row["seed"]): row["result"]["primary_dev"]["macro_f1"] for row in outcomes}
    comparisons = []
    for candidate, control in (("mts", "tperm"), ("mts", "srand"), ("tperm", "ms"), ("srand", "mt")):
        deltas = {str(seed): by_key[candidate, seed] - by_key[control, seed] for seed in master["seeds"]
                  if (candidate, seed) in by_key and (control, seed) in by_key}
        comparisons.append({"candidate": candidate, "control": control, "by_seed": deltas,
                            "mean": statistics.mean(deltas.values()) if deltas else None})
    completed = sum(not row["reused"] for row in outcomes)
    total = 3 if smoke else 6
    return {"lock": lock, "summary": summaries, "paired_macro_f1_deltas": comparisons,
            "completed_new_runs": completed, "total_new_runs": total, "complete": completed == total,
            "bridge_equivalence": bridge, "smoke_only": smoke, "test_loaded": False,
            "significance_claim": False, "scope": "Exploratory development annotation-content controls",
            "updated_at": now()}


def queue(master, smoke):
    configs, paths, lock = verify_lock(master)
    readiness = read_json(ROOT / master["readiness_path"])
    if readiness["lock"] != lock:
        raise ValueError("Preflight does not match frozen inputs")
    bridge = None
    if not smoke:
        checked = read_json(ROOT / master["smoke_output_dir"] / "suite_summary.json")
        if not checked["complete"] or not checked["smoke_only"] or checked["lock"] != lock or not checked["bridge_equivalence"]:
            raise ValueError("Smoke/bridge gate has not passed")
        bridge = bridge_equivalence(master)
    destination = ROOT / master["smoke_output_dir" if smoke else "output_dir"]
    destination.mkdir(parents=True, exist_ok=True)
    guard = destination / "active_queue.lock"
    try:
        descriptor = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if psutil.pid_exists(read_json(guard)["pid"]):
            raise RuntimeError("Queue active or PID reused")
        guard.unlink()
        descriptor = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, "w") as stream:
        json.dump({"pid": os.getpid()}, stream)
    outcomes, child, current, awake = [], None, None, False
    try:
        if os.name == "nt" and master["prevent_sleep_while_running"]:
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Could not prevent automatic sleep")
        if not smoke:
            for arm in ("m0", "mt", "ms", "mts"):
                for seed in master["seeds"]:
                    folder = (ROOT / "experiments/full_dev_v1" if arm == "mts" else ROOT / "experiments/aux_ablation_v1" / arm) / f"multitask_seed{seed}"
                    outcomes.append({"arm": arm, "seed": seed, "result": read_json(folder / "result.json"), "reused": True})
        order = ["bridge", *master["arms"]] if smoke else master["arms"]
        seeds = [42] if smoke else master["seeds"]
        write_json(destination / "suite_summary.json", summarize(outcomes, master, lock, smoke, bridge))
        for arm in order:
            for seed in seeds:
                if verify_lock(master)[2] != lock:
                    raise ValueError("Inputs changed during queue")
                current = {"arm": arm, "seed": seed}
                folder = destination / arm / f"multitask_seed{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                state = {"state": "running", "pid": os.getpid(), "current": current,
                         "completed_new_runs": sum(not r["reused"] for r in outcomes),
                         "total_new_runs": 3 if smoke else 6, "preventing_system_sleep": awake,
                         "test_loaded": False, "updated_at": now()}
                write_json(destination / "queue_state.json", state)
                if not (folder / "result.json").exists():
                    command = [sys.executable, "-u", "-m", "src.train_content", "--config", str(paths[arm].relative_to(ROOT)),
                               "--variant", "multitask", "--seed", str(seed)]
                    if smoke:
                        command.append("--smoke")
                    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
                    with (folder / "console.log").open("a", encoding="utf-8") as log:
                        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                 text=True, encoding="utf-8", errors="replace")
                        write_json(destination / "queue_state.json", dict(state, child_pid=child.pid))
                        for line in child.stdout:
                            log.write(line)
                            log.flush()
                            print(line.rstrip(), flush=True)
                        if child.wait() != 0:
                            raise RuntimeError(f"Run failed: {current}")
                        child = None
                expected = dict(lock["expected"])
                if smoke:
                    _, expected["subset_fingerprints"], _ = read_views(effective_config(configs[arm], True))
                _, result = check_run(folder, paths[arm], configs[arm], seed, smoke, expected)
                outcomes.append({"arm": arm, "seed": seed, "result": result, "reused": False})
                if arm == "bridge":
                    bridge = bridge_equivalence(master)
                write_json(destination / "suite_summary.json", summarize(outcomes, master, lock, smoke, bridge))
        write_json(destination / "queue_state.json", {"state": "complete", "pid": os.getpid(),
                   "completed_new_runs": 3 if smoke else 6, "total_new_runs": 3 if smoke else 6,
                   "test_loaded": False, "updated_at": now()})
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        write_json(destination / "queue_state.json", {"state": "failed", "pid": os.getpid(), "current": current,
                   "error": str(error), "test_loaded": False, "updated_at": now()})
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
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
