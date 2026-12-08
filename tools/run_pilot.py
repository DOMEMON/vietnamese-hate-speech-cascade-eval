from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from audit_common import ROOT, read_json, sha256, within, write_json


def main():
    parser = argparse.ArgumentParser(description="Sequential development-only pilot; completed verified runs are skipped")
    parser.add_argument("--config", default="configs/pilot_v1.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = within(ROOT, ROOT / args.config)
    config = read_json(config_path)
    data_sha = sha256(ROOT / config["data_dir"] / "manifest.json")
    destination = ROOT / ("experiments/smoke_v1" if args.smoke else config["output_dir"])
    seeds = config["seeds"][:1] if args.smoke else config["seeds"]
    outcomes, signatures = [], set()
    code_signatures = set()
    for seed in seeds:
        for variant in config["variants"]:
            folder = destination / f"{variant}_seed{seed}"
            result_path = folder / "result.json"
            if result_path.exists():
                metadata = read_json(folder / "metadata.json")
                expected_code = {f: sha256(ROOT / f) for f in ("src/train.py", "src/model.py", "src/alignment.py")}
                if metadata["config_sha256"] != sha256(config_path) or metadata["data_manifest_sha256"] != data_sha or metadata["code_sha256"] != expected_code:
                    raise ValueError(f"Completed run no longer matches frozen inputs: {variant}/{seed}")
                print(f"Verified completed run: {variant}/seed{seed}", flush=True)
            else:
                folder.mkdir(parents=True, exist_ok=True)
                write_json(destination / "queue_state.json", {"state": "running", "pid": os.getpid(),
                    "current_variant": variant, "current_seed": seed, "completed_runs": len(outcomes),
                    "total_runs": len(seeds) * len(config["variants"]), "test_loaded": False})
                command = [sys.executable, "-u", "-m", "src.train", "--config", args.config,
                           "--variant", variant, "--seed", str(seed)]
                if args.smoke:
                    command.append("--smoke")
                print(f"Starting {variant}/seed{seed}; test evaluator disabled", flush=True)
                environment = os.environ.copy()
                environment.update({"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"})
                with (folder / "console.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        print(line.rstrip(), flush=True)
                    exit_code = process.wait()
                    if exit_code != 0:
                        write_json(destination / "queue_state.json", {"state": "failed", "pid": os.getpid(),
                            "variant": variant, "seed": seed, "exit_code": exit_code, "completed_runs": len(outcomes)})
                        raise RuntimeError(f"Training failed: {variant}/seed{seed}; inspect its console.log")
            metadata = read_json(folder / "metadata.json")
            result = read_json(result_path)
            signatures.add(json.dumps(metadata["subset_fingerprints"], sort_keys=True))
            code_signatures.add(json.dumps(metadata["code_sha256"], sort_keys=True))
            if result["test_loaded"] or result["smoke_only"] != args.smoke:
                raise ValueError("Unexpected evaluation scope")
            outcomes.append({"metadata": metadata, "result": result})
    if len(signatures) != 1:
        raise ValueError("Compared systems used different data subsets")
    if len(code_signatures) != 1:
        raise ValueError("Training code changed within the suite")
    multi_params = {o["metadata"]["trainable_parameters"] for o in outcomes if o["result"]["variant"] != "pac"}
    if len(multi_params) != 1:
        raise ValueError("Multitask and target-attention controls differ in parameter count")
    summary = []
    for variant in config["variants"]:
        runs = [o["result"] for o in outcomes if o["result"]["variant"] == variant]
        values = [r["primary_dev"]["macro_f1"] for r in runs]
        summary.append({"variant": variant, "seeds": seeds, "runs": len(runs),
                        "mean_dev_macro_f1": statistics.mean(values),
                        "sample_sd_dev_macro_f1": statistics.stdev(values) if len(values) > 1 else None,
                        "mean_dev_accuracy": statistics.mean(r["primary_dev"]["accuracy"] for r in runs),
                        "mean_dev_offensive_f1": statistics.mean(r["primary_dev"]["per_class"][1]["f1"] for r in runs),
                        "mean_dev_hate_f1": statistics.mean(r["primary_dev"]["per_class"][2]["f1"] for r in runs)})
    report = {"protocol_id": config["protocol_id"], "summary": summary, "smoke_only": args.smoke,
              "matched_subsets": True, "matched_multitask_parameters": True, "test_loaded": False,
              "config_sha256": sha256(config_path), "data_manifest_sha256": data_sha,
              "scope": "Compatibility smoke" if args.smoke else "512-row training / 256-row primary-development pilot; exploratory only"}
    write_json(destination / "suite_summary.json", report)
    write_json(destination / "queue_state.json", {"state": "complete", "pid": os.getpid(),
        "completed_runs": len(outcomes), "total_runs": len(outcomes), "test_loaded": False})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
