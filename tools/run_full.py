from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import psutil
import torch

from audit_common import ROOT, read_json, sha256, within, write_json

sys.path.insert(0, str(ROOT))
from src.train import encode_views, read_views
from src.train_full import code_hashes


def environment_versions():
    return {name: importlib.metadata.version(name) for name in
            ("torch", "transformers", "tokenizers", "pyvi", "scikit-learn", "numpy")}


def freeze(config_path, config, destination, smoke):
    code = {**code_hashes(), "tools/run_full.py": sha256(ROOT / "tools/run_full.py"),
            "tools/audit_common.py": sha256(ROOT / "tools/audit_common.py")}
    lock = {"experiment_id": config["experiment_id"], "config": config,
            "config_sha256": sha256(config_path), "code_sha256": code,
            "data_manifest_sha256": sha256(ROOT / config["data_dir"] / "manifest.json"),
            "environment": environment_versions(), "smoke_only": smoke, "test_loaded": False}
    lock_path = destination / "suite_lock.json"
    if lock_path.exists() and read_json(lock_path) != lock:
        raise ValueError("Suite configuration, code, data manifest, or environment changed")
    write_json(lock_path, lock)
    return lock


def preflight(config_path, config):
    if config["test_evaluation_allowed"] or any(config[key] != 0 for key in ("train_limit", "dev_limit", "aux_dev_limit")):
        raise ValueError("Full development suite must use all frozen train/dev views and no test")
    pilot = read_json(ROOT / "experiments/pilot_v1/suite_summary.json")
    if pilot["smoke_only"] or pilot["test_loaded"] or not all(row["runs"] == 2 for row in pilot["summary"]):
        raise ValueError("Completed development pilot is required")
    manifest = read_json(ROOT / config["data_dir"] / "manifest.json")
    if manifest["test_texts_exported"] or manifest["test_labels_used"] or manifest["train_test_group_overlap"] or manifest["cross_task_train_dev_group_overlap"]:
        raise ValueError("Dataset manifest violates the protected split rules")
    snapshots = [row for row in read_json(ROOT / "audits/source_manifest.json")["snapshots"] if row["status"] == "available"]
    for entry in snapshots:
        if sha256(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError("Raw snapshot changed")
        if entry.get("source") and sha256(Path(entry["source"])) != entry["sha256"]:
            raise ValueError("Downloaded/historical source changed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    free_gpu = torch.cuda.mem_get_info()[0] / 1024**3
    disk_free = shutil.disk_usage(ROOT).free / 1024**3
    if free_gpu < config["min_free_gpu_gib"] or disk_free < config["min_free_disk_gib"]:
        raise RuntimeError("GPU memory or disk space below declared minimum")
    if psutil.virtual_memory().available < 3 * 1024**3:
        raise RuntimeError("Less than 3 GiB of available host memory")
    views, fingerprints, _ = read_views(config)
    _, alignment = encode_views(views, fingerprints, config)
    report = {"experiment_id": config["experiment_id"], "config_sha256": sha256(config_path),
              "code_sha256": code_hashes(), "data_manifest_sha256": sha256(ROOT / config["data_dir"] / "manifest.json"),
              "rows": {name: len(rows) for name, rows in views.items()}, "subset_fingerprints": fingerprints,
              "alignment": alignment, "raw_snapshots_verified": len(snapshots),
              "device": torch.cuda.get_device_name(), "free_gpu_gib": free_gpu,
              "disk_free_gib": disk_free, "environment": environment_versions(), "test_loaded": False,
              "overlap_scope": "Frozen exact, legacy-input, segmented-input and audited near-duplicate groups; not all possible paraphrases"}
    write_json(ROOT / "audits/full_dev_readiness_20261009.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Sequential frozen full-development suite with verified recovery")
    parser.add_argument("--config", default="configs/full_dev_v1.json")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = within(ROOT, ROOT / args.config)
    config = read_json(config_path)
    if args.preflight:
        preflight(config_path, config)
        return
    destination = within(ROOT, ROOT / config["smoke_output_dir" if args.smoke else "output_dir"])
    lock = freeze(config_path, config, destination, args.smoke)
    if not args.smoke:
        readiness = read_json(ROOT / "audits/full_dev_readiness_20261009.json")
        smoke = read_json(ROOT / config["smoke_output_dir"] / "suite_summary.json")
        for evidence in (readiness, smoke):
            if evidence["config_sha256"] != lock["config_sha256"] or evidence["code_sha256"] != code_hashes() or evidence["data_manifest_sha256"] != lock["data_manifest_sha256"] or evidence["test_loaded"]:
                raise ValueError("Preflight/smoke does not match current frozen training inputs")
        if not smoke["smoke_only"] or not smoke["matched_subsets"] or not smoke["matched_multitask_parameters"]:
            raise ValueError("Smoke did not validate controls")
    seeds = config["seeds"][:1] if args.smoke else config["seeds"]
    outcomes, signatures = [], set()
    current_variant, current_seed = None, None
    try:
        for seed in seeds:
            for variant in config["variants"]:
                current_variant, current_seed = variant, seed
                freeze(config_path, config, destination, args.smoke)
                folder = destination / f"{variant}_seed{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                write_json(destination / "queue_state.json", {"state": "running", "pid": os.getpid(),
                    "current_variant": variant, "current_seed": seed, "completed_runs": len(outcomes),
                    "total_runs": len(seeds) * len(config["variants"]), "test_loaded": False})
                result_path = folder / "result.json"
                if not result_path.exists():
                    command = [sys.executable, "-u", "-m", "src.train_full", "--config", args.config,
                               "--variant", variant, "--seed", str(seed)]
                    if args.smoke:
                        command.append("--smoke")
                    environment = os.environ.copy()
                    environment.update({"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"})
                    print(f"Starting/resuming {variant}/seed{seed}; test locked", flush=True)
                    with (folder / "console.log").open("a", encoding="utf-8") as log:
                        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                        write_json(destination / "queue_state.json", {"state": "running", "pid": os.getpid(),
                            "child_pid": process.pid, "current_variant": variant, "current_seed": seed,
                            "completed_runs": len(outcomes), "total_runs": len(seeds) * len(config["variants"]), "test_loaded": False})
                        for line in process.stdout:
                            log.write(line)
                            log.flush()
                            print(line.rstrip(), flush=True)
                        if process.wait() != 0:
                            raise RuntimeError(f"Training failed: {variant}/seed{seed}; inspect console.log")
                metadata, result = read_json(folder / "metadata.json"), read_json(result_path)
                if (metadata["config_sha256"] != lock["config_sha256"]
                        or metadata["data_manifest_sha256"] != lock["data_manifest_sha256"]
                        or metadata["code_sha256"] != code_hashes() or metadata["environment"] != lock["environment"]
                        or metadata["variant"] != variant or metadata["seed"] != seed
                        or result["variant"] != variant or result["seed"] != seed
                        or result["test_loaded"] or result["smoke_only"] != args.smoke):
                    raise ValueError("Completed run does not match the frozen suite")
                if sha256(folder / "dev_predictions.jsonl") != result["dev_predictions_sha256"]:
                    raise ValueError("Stored predictions changed")
                signatures.add(json.dumps(metadata["subset_fingerprints"], sort_keys=True))
                outcomes.append({"metadata": metadata, "result": result})
        params = {o["metadata"]["trainable_parameters"] for o in outcomes if o["result"]["variant"] != "pac"}
        if len(signatures) != 1 or len(params) != 1:
            raise ValueError("Unmatched datasets or multitask parameter count")
        summary = []
        for variant in config["variants"]:
            runs = [o["result"] for o in outcomes if o["result"]["variant"] == variant]
            metrics = {"macro_f1": [r["primary_dev"]["macro_f1"] for r in runs],
                       "accuracy": [r["primary_dev"]["accuracy"] for r in runs]}
            for label, name in enumerate(("clean_f1", "offensive_f1", "hate_f1")):
                metrics[name] = [r["primary_dev"]["per_class"][label]["f1"] for r in runs]
            summary.append({"variant": variant, "seeds": seeds, "runs": len(runs),
                "development_metrics": {name: {"mean": statistics.mean(values),
                    "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                    "by_seed": dict(zip(map(str, seeds), values))} for name, values in metrics.items()}})
        paired = []
        for candidate, control in (("multitask", "pac"), ("target_attention", "pac"), ("target_attention", "multitask")):
            differences = {str(seed): next(o["result"]["primary_dev"]["macro_f1"] for o in outcomes if o["result"]["variant"] == candidate and o["result"]["seed"] == seed)
                          - next(o["result"]["primary_dev"]["macro_f1"] for o in outcomes if o["result"]["variant"] == control and o["result"]["seed"] == seed) for seed in seeds}
            paired.append({"candidate": candidate, "control": control, "dev_macro_f1_differences": differences,
                           "mean_difference": statistics.mean(differences.values()), "significance_claim": False})
        report = {"experiment_id": config["experiment_id"], "summary": summary, "paired_differences": paired,
            "smoke_only": args.smoke, "matched_subsets": True, "matched_multitask_parameters": True,
            "test_loaded": False, "config_sha256": lock["config_sha256"], "code_sha256": code_hashes(),
            "data_manifest_sha256": lock["data_manifest_sha256"],
            "scope": "Compatibility smoke" if args.smoke else "All guarded training and development views; no final-test or independent-corpus claim"}
        write_json(destination / "suite_summary.json", report)
        write_json(destination / "queue_state.json", {"state": "complete", "pid": os.getpid(),
            "completed_runs": len(outcomes), "total_runs": len(outcomes), "test_loaded": False})
        print(json.dumps(report, indent=2), flush=True)
    except Exception as error:
        write_json(destination / "queue_state.json", {"state": "failed", "pid": os.getpid(),
            "variant": current_variant, "seed": current_seed, "completed_runs": len(outcomes),
            "error": str(error), "test_loaded": False})
        raise


if __name__ == "__main__":
    main()
