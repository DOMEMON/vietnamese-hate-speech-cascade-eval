from __future__ import annotations

import json

import psutil

from audit_common import ROOT, read_json


def alive(pid, marker):
    try:
        return bool(pid and any(marker in part for part in psutil.Process(pid).cmdline()))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def main():
    folder = ROOT / "experiments/full_dev_v1"
    path = folder / "queue_state.json"
    state = read_json(path) if path.exists() else {"state": "not_started"}
    report = {"queue": state, "worker_alive": alive(state.get("pid"), "run_full.py"),
              "training_child_alive": alive(state.get("child_pid"), "src.train_full"), "completed": []}
    for path in sorted(folder.glob("*/result.json")):
        result = read_json(path)
        report["completed"].append({"run": path.parent.name, "best_epoch": result["best_epoch"],
            "dev_macro_f1": result["primary_dev"]["macro_f1"], "test_loaded": result["test_loaded"]})
    if state.get("current_variant") and state.get("current_seed") is not None:
        run = folder / f"{state['current_variant']}_seed{state['current_seed']}"
        for filename in ("progress", "history"):
            path = run / f"{filename}.json"
            if path.exists():
                value = read_json(path)
                report[f"current_{filename}"] = value[-1] if filename == "history" and value else value
        report["resume_checkpoint_present"] = (run / "last_checkpoint.pt").exists()
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
