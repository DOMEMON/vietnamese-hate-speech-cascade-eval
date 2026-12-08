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
from tools.audit_common import ROOT, read_json, sha256, within, write_json
from src.train import encode_views, read_views
from src.train_full import code_hashes

NON_TRAINING_KEYS = {"experiment_id", "output_dir", "smoke_output_dir", "variants"}
PACKAGES = ("torch", "transformers", "tokenizers", "pyvi", "scikit-learn", "numpy")
SCRIPT_FILES = ("tools/run_aux_ablation.py", "tools/audit_common.py")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def training_config(config):
    return {key: value for key, value in config.items() if key not in NON_TRAINING_KEYS}


def effective_config(config, smoke):
    value = dict(config)
    if smoke:
        value.update(train_limit=24, dev_limit=12, aux_dev_limit=12, epochs=1,
                     checkpoint_every_updates=1, progress_every_updates=1,
                     output_dir=config["smoke_output_dir"])
    return value


def resolve_configs(master):
    base_path = within(ROOT, ROOT / master["base_config"])
    if sha256(base_path) != master["base_config_sha256"]:
        raise ValueError("Historical base configuration changed")
    base = read_json(base_path)
    if (master["test_evaluation_allowed"] or base["test_evaluation_allowed"]
            or master["seeds"] != base["seeds"] or master["seeds"] != [42, 2024, 3407]
            or master["reuse_reference_arm"] != "mts"
            or master["new_run_order"] != ["m0", "mt", "ms"]):
        raise ValueError("Protocol seeds, test lock or factorial order changed")
    expected = {"m0": (0.0, 0.0), "mt": (0.2, 0.0), "ms": (0.0, 0.1), "mts": (0.2, 0.1)}
    if set(master["arms"]) != set(expected):
        raise ValueError("Unexpected factorial arms")
    configs = {}
    for arm, (target, span) in expected.items():
        if master["arms"][arm] != {"target_loss_weight": target, "span_loss_weight": span}:
            raise ValueError("Unexpected auxiliary loss weights")
        config = dict(base)
        config.update(master["arms"][arm])
        config.update(experiment_id=f"{master['experiment_id']}_{arm}", variants=["multitask"],
                      output_dir=f"{master['output_dir']}/{arm}",
                      smoke_output_dir=f"{master['smoke_output_dir']}/{arm}")
        path = within(ROOT, ROOT / master["output_dir"] / "resolved_configs" / f"{arm}.json")
        if path.exists() and read_json(path) != config:
            raise ValueError("Resolved arm configuration changed")
        if not path.exists():
            write_json(path, config)
        configs[arm] = (path, config)
    return base, configs


def check_run(folder, config_path, config, seed, smoke, expected, check_model=False):
    metadata = read_json(folder / "metadata.json")
    result = read_json(folder / "result.json")
    checks = {
        "config_sha256": sha256(config_path), "code_sha256": expected["code_sha256"],
        "environment": expected["environment"], "data_manifest_sha256": expected["data_manifest_sha256"],
        "subset_fingerprints": expected["subset_fingerprints"], "variant": "multitask", "seed": seed,
        "smoke_only": smoke, "test_loaded": False,
    }
    if any(metadata.get(key) != value for key, value in checks.items()):
        raise ValueError(f"Run metadata mismatch: {folder}")
    if training_config(metadata["config"]) != training_config(effective_config(config, smoke)):
        raise ValueError(f"Training configuration mismatch: {folder}")
    if (metadata["parameters"] != expected["parameters"]
            or metadata["trainable_parameters"] != expected["trainable_parameters"]):
        raise ValueError("Graph parameter counts differ")
    expected_updates = metadata["updates_per_epoch"] * effective_config(config, smoke)["epochs"]
    if (result["seed"] != seed or result["variant"] != "multitask" or result["test_loaded"]
            or result["smoke_only"] != smoke or result["updates_completed"] != expected_updates
            or sha256(folder / "dev_predictions.jsonl") != result["dev_predictions_sha256"]):
        raise ValueError(f"Completed result or predictions mismatch: {folder}")
    if not 1 <= result["best_epoch"] <= effective_config(config, smoke)["epochs"]:
        raise ValueError("Invalid selected checkpoint epoch")
    if check_model and not (folder / "best_model.pt").exists():
        raise ValueError("Selected reference checkpoint missing")
    return metadata, result


def validate_references(master, base, configs):
    path = within(ROOT, ROOT / master["reference_dir"])
    old_lock = read_json(path / "suite_lock.json")
    versions = {package: importlib.metadata.version(package) for package in PACKAGES}
    core = code_hashes()
    if (old_lock["config_sha256"] != master["base_config_sha256"] or old_lock["environment"] != versions
            or old_lock["test_loaded"] or old_lock["smoke_only"]
            or any(old_lock["code_sha256"].get(key) != value for key, value in core.items())):
        raise ValueError("Reference suite is incompatible with the current trainer/environment")
    views, fingerprints, data_hash = read_views(base)
    first = read_json(path / f"multitask_seed{master['seeds'][0]}" / "metadata.json")
    expected = {"code_sha256": core, "environment": versions,
                "data_manifest_sha256": data_hash, "subset_fingerprints": fingerprints,
                "parameters": first["parameters"], "trainable_parameters": first["trainable_parameters"]}
    if training_config(configs["mts"][1]) != training_config(base):
        raise ValueError("MTS does not exactly match historical training")
    references = {}
    for seed in master["seeds"]:
        folder = path / f"multitask_seed{seed}"
        check_run(folder, ROOT / master["base_config"], base, seed, False, expected, check_model=True)
        references[str(seed)] = {"folder": str(folder.relative_to(ROOT)),
            "files": {name: sha256(folder / name) for name in
                      ("metadata.json", "result.json", "dev_predictions.jsonl", "best_model.pt")}}
    return expected, references, views


def prepare_lock(master_path, master, smoke):
    base, configs = resolve_configs(master)
    expected, references, views = validate_references(master, base, configs)
    lock = {"experiment_id": master["experiment_id"], "config_sha256": sha256(master_path),
            "master": master, "base_config_sha256": master["base_config_sha256"],
            "protocol_sha256": sha256(ROOT / master["protocol"]),
            "runner_sha256": {name: sha256(ROOT / name) for name in SCRIPT_FILES},
            "arm_config_sha256": {arm: sha256(value[0]) for arm, value in configs.items()},
            "reference_mts": references, **expected, "smoke_only": smoke, "test_loaded": False}
    destination = within(ROOT, ROOT / master["smoke_output_dir" if smoke else "output_dir"])
    path = destination / "suite_lock.json"
    if path.exists() and read_json(path) != lock:
        raise ValueError("Frozen auxiliary suite inputs changed; use a new protocol")
    if not path.exists():
        write_json(path, lock)
    return base, configs, lock, destination, views


def preflight(master_path, master):
    base, _, lock, _, views = prepare_lock(master_path, master, False)
    manifest = read_json(ROOT / base["data_dir"] / "manifest.json")
    if (any(base[key] for key in ("train_limit", "dev_limit", "aux_dev_limit"))
            or any(manifest[key] for key in ("test_texts_exported", "test_labels_used",
                                           "train_test_group_overlap", "cross_task_train_dev_group_overlap"))):
        raise ValueError("Protected split protocol violated")
    source_path = ROOT / "audits/source_manifest.json"
    snapshots = [s for s in read_json(source_path)["snapshots"] if s["status"] == "available"]
    for entry in snapshots:
        if sha256(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError("Raw snapshot changed")
        if entry.get("source") and sha256(Path(entry["source"])) != entry["sha256"]:
            raise ValueError("Original historical/downloaded source changed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    free_gpu = torch.cuda.mem_get_info()[0] / 1024**3
    free_disk = shutil.disk_usage(ROOT).free / 1024**3
    if free_gpu < base["min_free_gpu_gib"] or free_disk < base["min_free_disk_gib"]:
        raise RuntimeError("GPU/disk resources below protocol minimum")
    if psutil.virtual_memory().available < 3 * 1024**3:
        raise RuntimeError("Insufficient available host RAM")
    _, alignment = encode_views(views, lock["subset_fingerprints"], base)
    # Verify cached tensors against a separate preflight hash lock before every child.
    caches = {}
    for audit_path in sorted((ROOT / "data/cache/pilot_v1").glob("*.json")):
        audit = read_json(audit_path)
        if audit.get("cache_identity", {}).get("rows") in lock["subset_fingerprints"].values():
            for file in (audit_path, audit_path.with_suffix(".pt")):
                caches[str(file.relative_to(ROOT))] = sha256(file)
    if len(caches) != 8:
        raise ValueError("Expected exactly four frozen full-data tensor caches")
    report = {"lock": lock, "rows": {name: len(rows) for name, rows in views.items()},
              "alignment": alignment, "cache_sha256": caches,
              "source_manifest_sha256": sha256(source_path), "raw_snapshots_verified": len(snapshots),
              "device": torch.cuda.get_device_name(), "free_gpu_gib": free_gpu,
              "free_disk_gib": free_disk, "created_at": timestamp(), "test_loaded": False}
    path = ROOT / master["readiness_path"]
    if path.exists():
        previous = read_json(path)
        for key in ("lock", "cache_sha256", "source_manifest_sha256"):
            if previous[key] != report[key]:
                raise ValueError("Readiness input evidence changed")
    write_json(path, report)
    print(json.dumps({key: report[key] for key in ("rows", "device", "free_gpu_gib", "free_disk_gib",
                     "raw_snapshots_verified", "test_loaded")}, indent=2), flush=True)


def summary(master, lock, outcomes, smoke):
    rows, paired = [], []
    for arm in master["arms"]:
        runs = sorted([o for o in outcomes if o["arm"] == arm], key=lambda o: o["seed"])
        metrics = {"macro_f1": {}, "accuracy": {}}
        for run in runs:
            primary = run["result"]["primary_dev"]
            seed = str(run["seed"])
            for key in ("macro_f1", "accuracy"):
                metrics[key][seed] = primary[key]
            for label, name in enumerate(("clean", "offensive", "hate")):
                for metric in ("precision", "recall", "f1"):
                    metrics.setdefault(f"{name}_{metric}", {})[seed] = primary["per_class"][label][metric]
            cm = primary["confusion_matrix"]
            for name, count in {"off_to_clean": cm[1][0], "hate_to_clean": cm[2][0],
                                "clean_to_harmful": cm[0][1] + cm[0][2]}.items():
                metrics.setdefault(name, {})[seed] = count
        rows.append({"arm": arm, "runs": len(runs), "seeds": [o["seed"] for o in runs],
            "metrics": {key: {"by_seed": values, "mean": statistics.mean(values.values()) if values else None,
                        "sample_sd": statistics.stdev(values.values()) if len(values) > 1 else None}
                        for key, values in metrics.items()}})
    table = {(o["arm"], o["seed"]): o["result"]["primary_dev"]["macro_f1"] for o in outcomes}
    for candidate, control in (("mt", "m0"), ("ms", "m0"), ("mts", "m0"), ("mts", "mt"), ("mts", "ms")):
        values = {str(seed): table[candidate, seed] - table[control, seed] for seed in master["seeds"]
                  if (candidate, seed) in table and (control, seed) in table}
        paired.append({"candidate": candidate, "control": control, "by_seed": values,
                       "mean": statistics.mean(values.values()) if values else None})
    interaction = {str(seed): table["mts", seed] - table["mt", seed] - table["ms", seed] + table["m0", seed]
                   for seed in master["seeds"] if all((arm, seed) in table for arm in master["arms"])}
    required = 4 * (1 if smoke else len(master["seeds"]))
    return {"experiment_id": master["experiment_id"], "lock": lock, "summary": rows,
            "paired_macro_f1_deltas": paired, "factorial_interaction_by_seed": interaction,
            "completed_runs_including_reference": len(outcomes), "total_runs_including_reference": required,
            "complete": len(outcomes) == required, "smoke_only": smoke, "test_loaded": False,
            "matched_subsets": True, "matched_parameters": True, "significance_claim": False,
            "scope": master["analysis_scope"], "updated_at": timestamp()}


def queue(master_path, master, smoke):
    base, configs, lock, destination, _ = prepare_lock(master_path, master, smoke)
    readiness = read_json(ROOT / master["readiness_path"])
    full_lock = dict(lock, smoke_only=False)
    if readiness["lock"] != full_lock:
        raise ValueError("Readiness does not match frozen suite")
    if not smoke:
        checked = read_json(ROOT / master["smoke_output_dir"] / "suite_summary.json")
        if (not checked["complete"] or not checked["smoke_only"] or checked["test_loaded"]
                or checked["lock"] != dict(lock, smoke_only=True)
                or not checked["matched_subsets"] or not checked["matched_parameters"]):
            raise ValueError("Four-arm smoke did not validate frozen inputs")
    guard = destination / "active_queue.lock"
    guard.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pid = read_json(guard)["pid"]
        if psutil.pid_exists(pid):
            raise RuntimeError(f"Queue already active or PID reused: {pid}")
        guard.unlink()
        descriptor = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "created_at": timestamp()}, stream)
    outcomes, child, current = [], None, None
    awake = False
    try:
        if os.name == "nt" and master["prevent_sleep_while_running"]:
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Windows sleep-prevention request failed")
        if not smoke:
            for seed in master["seeds"]:
                folder = ROOT / master["reference_dir"] / f"multitask_seed{seed}"
                _, result = check_run(folder, ROOT / master["base_config"], base, seed, False, lock)
                outcomes.append({"arm": "mts", "seed": seed, "result": result, "reused": True})
        write_json(destination / "suite_summary.json", summary(master, lock, outcomes, smoke))
        seeds = master["seeds"][:1] if smoke else master["seeds"]
        order = list(master["arms"]) if smoke else master["new_run_order"]
        for arm in order:
            config_path, config = configs[arm]
            for seed in seeds:
                current = {"arm": arm, "seed": seed}
                _, _, repeated_lock, _, _ = prepare_lock(master_path, master, smoke)
                if repeated_lock != lock:
                    raise ValueError("Frozen suite changed during queue")
                for file, digest in readiness["cache_sha256"].items():
                    if sha256(ROOT / file) != digest:
                        raise ValueError("Encoded train/dev cache changed")
                folder = ROOT / effective_config(config, smoke)["output_dir"] / f"multitask_seed{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                state = {"state": "running", "pid": os.getpid(), "current": current,
                         "completed_new_runs": sum(not o["reused"] for o in outcomes),
                         "total_new_runs": len(order) * len(seeds), "reused_reference_runs": 0 if smoke else 3,
                         "preventing_system_sleep": awake, "test_loaded": False, "updated_at": timestamp()}
                write_json(destination / "queue_state.json", state)
                if not (folder / "result.json").exists():
                    command = [sys.executable, "-u", "-m", "src.train_full", "--config",
                               str(config_path.relative_to(ROOT)), "--variant", "multitask", "--seed", str(seed)]
                    if smoke:
                        command.append("--smoke")
                    environment = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                                       TOKENIZERS_PARALLELISM="false")
                    print(f"Starting/resuming {arm}/seed{seed}; test locked", flush=True)
                    with (folder / "console.log").open("a", encoding="utf-8") as log:
                        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                        write_json(destination / "queue_state.json", dict(state, child_pid=child.pid))
                        for line in child.stdout:
                            log.write(line)
                            log.flush()
                            print(line.rstrip(), flush=True)
                        if child.wait() != 0:
                            raise RuntimeError(f"Training failed for {current}; see console.log")
                        child = None
                expected = dict(lock)
                if smoke:
                    smoke_config = effective_config(config, True)
                    _, expected["subset_fingerprints"], _ = read_views(smoke_config)
                _, result = check_run(folder, config_path, config, seed, smoke, expected)
                outcomes.append({"arm": arm, "seed": seed, "result": result, "reused": False})
                write_json(destination / "suite_summary.json", summary(master, lock, outcomes, smoke))
        write_json(destination / "queue_state.json", {"state": "complete", "pid": os.getpid(),
                   "completed_new_runs": len(order) * len(seeds), "total_new_runs": len(order) * len(seeds),
                   "reused_reference_runs": 0 if smoke else 3, "test_loaded": False, "updated_at": timestamp()})
        print("All declared auxiliary ablations completed; test remains locked.", flush=True)
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        write_json(destination / "queue_state.json", {"state": "failed", "pid": os.getpid(),
                   "current": current, "error": str(error), "test_loaded": False, "updated_at": timestamp()})
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        guard.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Frozen same-graph target/span factorial ablation; dev only")
    parser.add_argument("--config", default="configs/aux_ablation_v1.json")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--preflight", action="store_true")
    phase.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    path = within(ROOT, ROOT / args.config)
    master = read_json(path)
    if args.preflight:
        preflight(path, master)
    else:
        queue(path, master, args.smoke)


if __name__ == "__main__":
    main()
