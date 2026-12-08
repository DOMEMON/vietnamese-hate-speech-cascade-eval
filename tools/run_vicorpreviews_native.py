"""Frozen, resumable paired native M0/MS queue with preflight and smoke gates."""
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
from huggingface_hub import try_to_load_from_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train_vicorpreviews import code_hashes
from src.vicorpreviews_data import load_native_tensors, read_native_views, validate_config
from src.vicorpreviews_metrics import native_span_summary
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.prepare_content_controls import immutable_json
from tools.run_aux_ablation import PACKAGES, check_run, effective_config

MASTER = ROOT / "configs/vicorpreviews_native_v1.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_lock(master):
    if master["test_evaluation_allowed"] or master["arms"] != ["m0", "ms"] or master["seeds"] != [42, 2024, 3407]:
        raise ValueError("Native suite scope changed")
    configs, paths = {}, {}
    for arm in master["arms"]:
        paths[arm] = ROOT / master["output_dir"] / "resolved_configs" / f"{arm}.json"
        configs[arm] = read_json(paths[arm])
        validate_config(configs[arm])
    ignored = {"experiment_id", "native_arm", "span_loss_weight", "output_dir", "smoke_output_dir"}
    normalize = lambda cfg: {k: v for k, v in cfg.items() if k not in ignored}
    if normalize(configs["m0"]) != normalize(configs["ms"]):
        raise ValueError("Matched native arms differ beyond declared loss coefficient")
    if sha256(ROOT / master["base_config"]) != master["base_config_sha256"]:
        raise ValueError("Frozen training base changed")
    preparation = read_json(ROOT / "audits/vicorpreviews_native_preparation_v1.json")
    hashes = dict(preparation["input_sha256"])
    reference = read_json(ROOT / "audits/content_controls_analysis_v1/analysis.json")
    hashes.update({str(ROOT / k): v for k, v in reference["provenance"]["input_sha256"].items()})
    for p, expected in hashes.items():
        if sha256(Path(p)) != expected:
            raise ValueError(f"Preserved native/historical input changed: {p}")
    views, fingerprints, manifest_hash = read_native_views(configs["m0"])
    if len(views["train"]) != 16913 or len(views["dev"]) != 2120:
        raise ValueError("Native full-data row count changed")
    bundle_path = ROOT / configs["m0"]["native_bundle"]
    if sha256(bundle_path) != configs["m0"]["native_bundle_sha256"]:
        raise ValueError("Native bundle identity changed")
    bundle = read_json(bundle_path)
    if bundle["fingerprints"] != fingerprints or bundle["test_loaded"]:
        raise ValueError("Native tensor row order differs from views")
    files = [MASTER, Path(__file__), ROOT / master["protocol"], ROOT / "tools/prepare_vicorpreviews_native_v1.py",
             ROOT / "audits/vicorpreviews_native_preparation_v1.json", bundle_path,
             ROOT / master["data_dir"] / "manifest.json", *paths.values()]
    files.extend(ROOT / name for name in code_hashes())
    manifest = read_json(ROOT / master["data_dir"] / "manifest.json")
    for entry in [*manifest["files"].values(), *bundle["tensors"].values()]:
        path = ROOT / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError("Native view/tensor changed")
        files.append(path)
    origin = {}
    for filename in ("pytorch_model.bin", "config.json"):
        path = try_to_load_from_cache(configs["m0"]["model_name"], filename, revision=configs["m0"]["model_revision"])
        if not isinstance(path, str):
            raise ValueError("Original pinned encoder must be locally cached")
        origin[filename] = {"path": path, "sha256": sha256(Path(path))}
        files.append(Path(path))
    hashes.update({str(p): sha256(p) for p in files})
    old_lock = read_json(ROOT / "experiments/aux_ablation_v1/suite_lock.json")
    environment = {name: importlib.metadata.version(name) for name in PACKAGES}
    if environment != old_lock["environment"]:
        raise ValueError("Frozen core runtime versions changed")
    expected = {"code_sha256": code_hashes(), "environment": environment, "data_manifest_sha256": manifest_hash,
                "subset_fingerprints": fingerprints, "parameters": old_lock["parameters"],
                "trainable_parameters": old_lock["trainable_parameters"]}
    lock = {"master": master, "config_sha256": sha256(MASTER), "input_sha256": hashes,
            "expected": expected, "encoder_origin": origin, "test_loaded": False}
    immutable_json(ROOT / master["output_dir"] / "suite_lock.json", lock)
    return configs, paths, lock


def preflight(master):
    configs, _, lock = verify_lock(master)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    free_gpu = torch.cuda.mem_get_info()[0] / 1024**3
    free_disk = shutil.disk_usage(ROOT).free / 1024**3
    if free_gpu < configs["m0"]["min_free_gpu_gib"] or free_disk < configs["m0"]["min_free_disk_gib"]:
        raise RuntimeError("GPU/disk minimum not met")
    for arm, config in configs.items():
        for smoke in (False, True):
            effective = effective_config(config, smoke)
            views, fingerprints, _ = read_native_views(effective)
            datasets, audits = load_native_tensors(views, fingerprints, effective)
            if audits["train"]["target_annotation_rows"] or not audits["train"]["positive_span_tokens"]:
                raise ValueError("Native absence/span support gate failed")
            if not all(count > 0 for count in torch.bincount(datasets["train"].values["main_labels"], minlength=3)):
                raise ValueError("Native train subset lacks a class")
    write_json(ROOT / master["readiness_path"], {"lock": lock, "free_gpu_gib": free_gpu,
               "free_disk_gib": free_disk, "created_at": now(), "test_loaded": False})
    print(json.dumps({"preflight": "passed", "train_rows": 16913, "dev_rows": 2120,
                      "free_gpu_gib": free_gpu, "free_disk_gib": free_disk, "test_loaded": False}), flush=True)


def validate_run(folder, path, config, seed, smoke, expected):
    effective = effective_config(config, smoke)
    views, fingerprints, _ = read_native_views(effective)
    expected = dict(expected, subset_fingerprints=fingerprints)
    meta, result = check_run(folder, path, config, seed, smoke, expected, check_model=True)
    if (meta["target_annotations_available"] or result["native_arm"] != config["native_arm"]
            or meta["alignment"]["train"]["target_annotation_rows"] or result["target_dev"]["status"] != "no_native_target_annotations"):
        raise ValueError("Native target absence changed")
    history = read_json(folder / "history.json")
    if [h["epoch"] for h in history] != list(range(1, effective["epochs"] + 1)):
        raise ValueError("Native training history incomplete")
    best = max(history, key=lambda h: h["primary_dev"]["macro_f1"])
    if best["epoch"] != result["best_epoch"] or best["primary_dev"] != result["primary_dev"]:
        raise ValueError("Native selected checkpoint mismatch")
    predictions = [json.loads(line) for line in (folder / "dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    values = align_predictions(predictions, views["dev"])
    score = metrics([r["main_label"] for r in views["dev"]], values)
    if score["confusion_matrix"] != result["primary_dev"]["confusion_matrix"] or abs(score["macro_f1"] - result["primary_dev"]["macro_f1"]) > 1e-12:
        raise ValueError("Native primary metrics do not reproduce")
    span_path = folder / "span_dev_predictions.jsonl"
    if sha256(span_path) != result["native_span_dev"]["prediction_sha256"]:
        raise ValueError("Native span export changed")
    records = [json.loads(line) for line in span_path.read_text(encoding="utf-8").splitlines()]
    if [r["row_id"] for r in records] != [r["row_id"] for r in views["dev"]] or any(r["split"] != "dev" for r in records):
        raise ValueError("Native span dev rows differ")
    recomputed = native_span_summary(records)
    if any(result["native_span_dev"][key] != value for key, value in recomputed.items()):
        raise ValueError("Native span metrics do not reproduce")
    if sha256(folder / "best_model.pt") != result["selected_model_sha256"]:
        raise ValueError("Selected native model changed")
    if smoke:
        checkpoint = torch.load(folder / "last_checkpoint.pt", map_location="cpu", weights_only=True)
        if (checkpoint["update"] != result["updates_completed"] or checkpoint["epoch"] != 2
                or checkpoint["identity"]["config_sha256"] != sha256(path) or not checkpoint["rng"]["cuda"]):
            raise ValueError("Native smoke recovery checkpoint is incomplete")
    return meta, result


def summary(outcomes, lock, smoke):
    arms = []
    for arm in ("m0", "ms"):
        runs = [r for r in outcomes if r["arm"] == arm]
        if not runs:
            continue
        values = {}
        for run in runs:
            result, seed = run["result"], str(run["seed"])
            flat = {k: result["primary_dev"][k] for k in ("macro_f1", "accuracy")}
            for label, name in enumerate(("clean", "offensive", "hate")):
                flat.update({f"{name}_{key}": result["primary_dev"]["per_class"][label][key] for key in ("precision", "recall", "f1")})
            flat.update(result["error_counts"])
            for key in ("positive_gold_mean_character_f1", "empty_gold_false_positive_rate", "positive_gold_any_prediction_recall"):
                if result["native_span_dev"][key] is not None:
                    flat[f"span_{key}"] = result["native_span_dev"][key]
            for key, value in flat.items():
                values.setdefault(key, {})[seed] = value
        arms.append({"arm": arm, "runs": len(runs), "metrics": {key: {
            "by_seed": by_seed, "mean": statistics.mean(by_seed.values()),
            "sample_sd": statistics.stdev(by_seed.values()) if len(by_seed) > 1 else None}
            for key, by_seed in values.items()}})
    pairs = {(r["arm"], r["seed"]): r["result"]["primary_dev"]["macro_f1"] for r in outcomes}
    deltas = {str(seed): pairs["ms", seed] - pairs["m0", seed] for seed in lock["master"]["seeds"]
              if ("ms", seed) in pairs and ("m0", seed) in pairs}
    return {"lock": lock, "summary": arms, "paired_ms_minus_m0_macro_f1": deltas,
            "paired_delta_mean": statistics.mean(deltas.values()) if deltas else None,
            "completed_runs": len(outcomes), "total_runs": 2 if smoke else 6,
            "complete": len(outcomes) == (2 if smoke else 6), "smoke_only": smoke,
            "test_loaded": False, "scope": "Native ViCorpReviews development adaptation", "updated_at": now()}


def compare_pair_metadata(old, new):
    fields = ("initial_model_state_sha256", "subset_fingerprints", "parameters", "trainable_parameters",
              "span_positive_weight_train_only", "class_counts_train_only", "code_sha256", "environment", "alignment")
    if any(old[k] != new[k] for k in fields):
        raise ValueError("M0/MS pair differs in initialization, graph, data or training statistics")


def queue(master, smoke):
    configs, paths, lock = verify_lock(master)
    if read_json(ROOT / master["readiness_path"])["lock"] != lock:
        raise ValueError("Native readiness lock changed")
    if not smoke:
        checked = read_json(ROOT / master["smoke_output_dir"] / "suite_summary.json")
        if not checked["complete"] or not checked["smoke_only"] or checked["lock"] != lock or not checked["paired_initialization_verified"]:
            raise ValueError("Matching native smoke has not passed")
    destination = ROOT / master["smoke_output_dir" if smoke else "output_dir"]
    destination.mkdir(parents=True, exist_ok=True)
    guard = destination / "active_queue.lock"
    if guard.exists():
        if psutil.pid_exists(read_json(guard)["pid"]):
            raise RuntimeError("Native queue active or PID reused")
        guard.unlink()
    with guard.open("x") as stream:
        json.dump({"pid": os.getpid()}, stream)
    outcomes, child, current, awake = [], None, None, False
    try:
        if os.name == "nt" and master["prevent_sleep_while_running"]:
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError("Windows sleep prevention failed")
        seeds = [42] if smoke else master["seeds"]
        write_json(destination / "suite_summary.json", summary(outcomes, lock, smoke))
        for seed in seeds:
            pair = {}
            for arm in master["arms"]:
                if verify_lock(master)[2] != lock:
                    raise ValueError("Native inputs changed during queue")
                current = {"arm": arm, "seed": seed}
                folder = destination / arm / f"multitask_seed{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                state = {"state": "running", "pid": os.getpid(), "current": current, "completed_runs": len(outcomes),
                         "total_runs": 2 if smoke else 6, "preventing_system_sleep": awake, "test_loaded": False, "updated_at": now()}
                write_json(destination / "queue_state.json", state)
                if not (folder / "result.json").exists():
                    command = [sys.executable, "-u", "-m", "src.train_vicorpreviews", "--config", str(paths[arm].relative_to(ROOT)), "--seed", str(seed)]
                    if smoke:
                        command.append("--smoke")
                    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                               HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
                    with (folder / "console.log").open("a", encoding="utf-8") as log:
                        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                 text=True, encoding="utf-8", errors="replace")
                        write_json(destination / "queue_state.json", dict(state, child_pid=child.pid))
                        for line in child.stdout:
                            log.write(line)
                            log.flush()
                            print(line.rstrip(), flush=True)
                        if child.wait() != 0:
                            raise RuntimeError(f"Native training failed: {current}")
                        child = None
                meta, result = validate_run(folder, paths[arm], configs[arm], seed, smoke, lock["expected"])
                pair[arm] = meta
                if arm == "ms":
                    compare_pair_metadata(pair["m0"], pair["ms"])
                outcomes.append({"arm": arm, "seed": seed, "result": result})
                payload = summary(outcomes, lock, smoke)
                payload["paired_initialization_verified"] = arm == "ms"
                write_json(destination / "suite_summary.json", payload)
        write_json(destination / "queue_state.json", {"state": "complete", "pid": os.getpid(), "completed_runs": len(outcomes),
                   "total_runs": 2 if smoke else 6, "test_loaded": False, "updated_at": now()})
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
