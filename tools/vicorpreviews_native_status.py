import json
import sys
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json


def main():
    master = read_json(ROOT / "configs/vicorpreviews_native_v1.json")
    destination = ROOT / master["output_dir"]
    state_path = destination / "queue_state.json"
    state = read_json(state_path) if state_path.exists() else {"state": "not_started"}
    launcher_path = destination / "launcher.json"
    if not state_path.exists() and launcher_path.exists():
        launch = read_json(launcher_path)
        state = {"state": "starting", "phase": "verify_frozen_inputs", "pid": launch["pid"],
                 "launched_at": launch["launched_at"], "test_loaded": False}
    active = False
    try:
        if state.get("pid"):
            p = psutil.Process(state["pid"])
            active = p.is_running() and any("run_vicorpreviews_native.py" in arg for arg in p.cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    runs = []
    for seed in master["seeds"]:
        for arm in master["arms"]:
            folder = destination / arm / f"multitask_seed{seed}"
            row = {"arm": arm, "seed": seed, "state": "pending"}
            if (folder / "result.json").exists():
                result = read_json(folder / "result.json")
                row.update(state="complete", dev_macro_f1=result["primary_dev"]["macro_f1"], best_epoch=result["best_epoch"])
            elif active and state.get("current") == {"arm": arm, "seed": seed}:
                row["state"] = "running"
            elif (folder / "progress.json").exists():
                row["state"] = "interrupted"
            if (folder / "progress.json").exists():
                row["progress"] = read_json(folder / "progress.json")
            runs.append(row)
    print(json.dumps({"queue": state, "queue_process_alive": active, "completed_runs": sum(r["state"] == "complete" for r in runs),
                      "total_runs": 6, "runs": runs, "test_loaded": False}, indent=2))


if __name__ == "__main__":
    main()
