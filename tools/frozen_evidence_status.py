"""Read-only status for the bounded frozen evidence probe."""
import json
import sys
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json

out = ROOT / 'experiments/frozen_evidence_probe_v1'
report = {}
for name in ('queue_state', 'suite_summary', 'budget_ledger'):
    p = out / f'{name}.json'
    if p.exists():
        report[name] = read_json(p)
state = report.get('queue_state', {})
report['supervisor_pid_alive'] = bool(state.get('pid') and psutil.pid_exists(state['pid'])) if state else None
report['worker_pid_alive'] = bool(state.get('child_pid') and psutil.pid_exists(state['child_pid'])) if state else None
report['progress'] = {}
for seed in (42, 2024, 3407):
    path = out / f'seed{seed}/progress.json'
    if path.exists():
        report['progress'][str(seed)] = read_json(path)
print(json.dumps(report, indent=2))
