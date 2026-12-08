from __future__ import annotations

import json
import sys
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json


def main():
    master = read_json(ROOT / "configs/aux_ablation_v1.json")
    destination = ROOT / master["output_dir"]
    state_path = destination / "queue_state.json"
    state = read_json(state_path) if state_path.exists() else {"state": "not_started"}
    active = False
    if state.get("pid"):
        try:
            process = psutil.Process(state["pid"])
            active = process.is_running() and any("run_aux_ablation.py" in arg for arg in process.cmdline())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    runs = []
    for arm in master["new_run_order"]:
        for seed in master["seeds"]:
            folder = destination / arm / f"multitask_seed{seed}"
            row = {"arm": arm, "seed": seed, "state": "pending"}
            if (folder / "result.json").exists():
                result = read_json(folder / "result.json")
                row.update(state="complete", dev_macro_f1=result["primary_dev"]["macro_f1"],
                           best_epoch=result["best_epoch"], elapsed_seconds=result["elapsed_seconds"])
            elif (folder / "progress.json").exists():
                row.update(state="running" if active and state.get("current") == {"arm": arm, "seed": seed}
                           else "interrupted", progress=read_json(folder / "progress.json"))
            elif active and state.get("current") == {"arm": arm, "seed": seed}:
                row["state"] = "initializing"
            runs.append(row)
    print(json.dumps({"queue": state, "queue_process_alive": active,
        "completed_new_runs": sum(r["state"] == "complete" for r in runs), "total_new_runs": len(runs),
        "runs": runs, "test_evaluation_allowed": False}, indent=2))


if __name__ == "__main__":
    main()
