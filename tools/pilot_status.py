from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import psutil

from audit_common import ROOT, read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description="Read pilot progress; optionally verify source integrity")
    parser.add_argument("--verify-sources", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "experiments/pilot_v1"
    state_path = folder / "queue_state.json"
    state = read_json(state_path) if state_path.exists() else {"state": "not_started"}
    pid = state.get("pid")
    alive = False
    if pid and psutil.pid_exists(pid):
        try:
            alive = any("run_pilot.py" in argument for argument in psutil.Process(pid).cmdline())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    progress = {"queue": state, "worker_alive": alive, "completed": []}
    for path in sorted(folder.glob("*/result.json")):
        result = read_json(path)
        progress["completed"].append({"run": path.parent.name, "best_epoch": result["best_epoch"],
                                     "dev_macro_f1": result["primary_dev"]["macro_f1"], "test_loaded": result["test_loaded"]})
    if state.get("current_variant") and state.get("current_seed") is not None:
        current = folder / f"{state['current_variant']}_seed{state['current_seed']}" / "history.json"
        if current.exists():
            progress["current_last_epoch"] = read_json(current)[-1]
    if args.verify_sources:
        source = read_json(ROOT / "audits/source_manifest.json")
        baseline = read_json(ROOT / "audits/baseline_manifest.json")
        entries = [r for r in source["snapshots"] if r["status"] == "available"] + baseline["files"]
        for run in baseline["runs"]:
            entries.extend(run["evidence_files"])
        checked = 0
        for entry in entries:
            if sha256(ROOT / entry["path"]) != entry["sha256"]:
                raise ValueError("Snapshot modified")
            if entry.get("source") and sha256(Path(entry["source"])) != entry["sha256"]:
                raise ValueError("Historical/downloaded source modified")
            checked += 1
        environment = {name: importlib.metadata.version(name) for name in
                       ("torch", "transformers", "tokenizers", "pyvi", "scikit-learn", "numpy")}
        smoke = read_json(ROOT / "experiments/smoke_v1/suite_summary.json")
        integrity = {"date": "2026-10-09", "checked_source_and_snapshot_records": checked,
                     "all_hashes_match": True, "environment": environment,
                     "smoke_completed_variants": [s["variant"] for s in smoke["summary"]],
                     "smoke_matched_controls": smoke["matched_multitask_parameters"] and smoke["matched_subsets"],
                     "smoke_test_loaded": smoke["test_loaded"]}
        write_json(ROOT / "audits/pilot_readiness_20261009.json", integrity)
        progress["source_integrity"] = integrity
    print(json.dumps(progress, indent=2), flush=True)


if __name__ == "__main__":
    main()
