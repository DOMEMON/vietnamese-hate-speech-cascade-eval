"""Read-only progress report for the matched linear/span queue."""
import json
import sys
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json


def main():
    out = ROOT / 'experiments/linear_span_v1'
    report = {}
    for name in ('queue_state', 'suite_summary', 'budget_ledger'):
        path = out / f'{name}.json'
        if path.exists():
            report[name] = read_json(path)
    state = report.get('queue_state', {})
    report['supervisor_pid_alive'] = bool(state.get('pid') and psutil.pid_exists(state['pid']))
    report['worker_pid_alive'] = bool(state.get('child_pid') and psutil.pid_exists(state['child_pid']))
    report['stop_requested'] = (out / 'STOP_REQUESTED').exists()
    report['runs'] = {}
    for arm in ('l0', 'ls'):
        for seed in (42, 2024, 3407):
            folder = out / arm / f'mean_span_seed{seed}'
            entry = {}
            for name in ('progress', 'history', 'result'):
                path = folder / f'{name}.json'
                if path.exists():
                    entry[name] = read_json(path)
            if entry:
                report['runs'][f'{arm}:{seed}'] = entry
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
