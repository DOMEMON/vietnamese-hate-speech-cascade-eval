"""Read baseline progress without loading models or datasets."""
import json
import sys
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json


def main():
    output = ROOT / "experiments/native_baselines_v1"
    state = read_json(output / "queue_state.json") if (output / "queue_state.json").exists() else {"state": "not_started"}
    summary = read_json(output / "suite_summary.json") if (output / "suite_summary.json").exists() else {}
    report = {"queue": state, "supervisor_alive": psutil.pid_exists(state.get("pid", -1)),
              "validated_completed_runs": summary.get("completed_runs", 0), "total_runs": 6, "runs": []}
    smoke = ROOT / "experiments/native_baselines_smoke_v1/queue_state.json"
    if smoke.exists():
        report["smoke_queue"] = read_json(smoke)
    ledger_path = output / "budget_ledger.json"
    if ledger_path.exists():
        ledger = read_json(ledger_path)
        report["worker_hours_charged_or_active"] = (ledger["charged_seconds"] + (ledger.get("active") or {}).get("seconds", 0)) / 3600
        report["worker_hour_limit"] = 30
        report["full_slots_started"] = ledger["full_slots_started"]
    for seed in (42, 2024, 3407):
        for arm in ("phobert_linear", "visobert_linear"):
            folder = output / arm / f"mean_linear_seed{seed}"
            run = {"arm": arm, "seed": seed, "state": "pending"}
            if (folder / "result.json").exists():
                result = read_json(folder / "result.json")
                run.update(state="worker_completed", macro_f1=result["primary_dev"]["macro_f1"], best_epoch=result["best_epoch"])
            elif (folder / "progress.json").exists():
                run.update(state="in_progress", **read_json(folder / "progress.json"))
            elif (folder / "metadata.json").exists():
                run.update(state="initialized")
            report["runs"].append(run)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
