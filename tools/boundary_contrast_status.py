"""Read-only status; never starts or changes a training run."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json

out = ROOT / 'experiments/boundary_contrast_v1'
state = read_json(out / 'queue_state.json') if (out / 'queue_state.json').exists() else {'state': 'not_started'}
if state.get('current'):
    current = state['current']
    path = out / current['arm'] / f"seed{current['seed']}" / 'progress.json'
    if path.exists():
        state['worker_progress'] = read_json(path)
if (out / 'suite_summary.json').exists():
    state['suite'] = read_json(out / 'suite_summary.json')
print(json.dumps(state, indent=2))
