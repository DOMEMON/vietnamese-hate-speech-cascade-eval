"""Read the intervention queue state without loading models or datasets."""
import json
import sys
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json


def main():
    output = ROOT / "experiments/native_span_weight_v1"
    state_path = output / "queue_state.json"
    if not state_path.exists():
        print(json.dumps({"state": "not_started", "output": str(output)}))
        return
    state = read_json(state_path)
    summary_path = output / "suite_summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    report = {"queue": state, "supervisor_alive": psutil.pid_exists(state.get("pid", -1)),
              "completed_new_runs": summary.get("completed_new_runs", 0),
              "total_new_runs": 3, "test_loaded": False, "runs": []}
    for seed in (42, 2024, 3407):
        folder = output / "ms_w1" / f"multitask_seed{seed}"
        run = {"seed": seed}
        if (folder / "result.json").exists():
            result = read_json(folder / "result.json")
            run.update(state="worker_completed", best_epoch=result["best_epoch"],
                       macro_f1=result["primary_dev"]["macro_f1"], elapsed_seconds=result["elapsed_seconds"])
        elif (folder / "progress.json").exists():
            run.update(read_json(folder / "progress.json"))
        elif (folder / "metadata.json").exists():
            run.update(state="initialized")
        else:
            run.update(state="pending")
        report["runs"].append(run)
    budget = output / "budget_ledger.json"
    if budget.exists():
        ledger = read_json(budget)
        report["worker_seconds_charged_or_active"] = ledger["charged_seconds"] + (ledger.get("active") or {}).get("seconds", 0)
        report["full_seeds_started"] = ledger["full_seeds_started"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
