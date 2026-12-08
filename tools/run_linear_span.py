"""Six-run matched linear/span queue with frozen inputs and checkpointed pause."""
from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.linear_span import ARMS, REFERENCE, load_data, validate_config
from src.train_linear_span import code_hashes
from src.vicorpreviews_metrics import native_span_summary
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.analyze_content_controls import verify_score
from tools.analyze_vicorpreviews_native import validate_span_rows
from tools.prepare_content_controls import immutable_json
from tools.run_aux_ablation import PACKAGES, effective_config
from tools.run_native_baselines import validate_probabilities
from tools.run_native_span_weight import aggregate, compare_results, flatten, other_workers, recover_budget, require_budget, resources, stop_worker, verify_hashes
from tools.run_vicorpreviews_native import now

MASTER = ROOT / 'configs/linear_span_v1.json'
OWN = ('tools/run_linear_span.py', 'tools/start_linear_span.ps1', 'tests/test_linear_span.py',
       'tools/run_native_baselines.py', 'tools/run_native_span_weight.py', 'tools/run_vicorpreviews_native.py',
       'tools/analyze_aux_ablation.py', 'tools/analyze_content_controls.py', 'tools/analyze_vicorpreviews_native.py',
       'tools/prepare_content_controls.py',
       'audits/linear_span_validator_repair_20261019/README.md',
       'audits/linear_span_validator_repair_20261019/suite_lock.json',
       'audits/linear_span_validator_repair_20261019/tools__run_linear_span.py',
       'audits/linear_span_validator_repair_20261019/tests__test_linear_span.py',
       'audits/linear_span_validator_repair_20261019/experiments__linear_span_smoke_v1__queue_state.json')
PAIR_FIELDS = ('initial_model_state_sha256', 'parameters', 'trainable_parameters', 'subset_fingerprints',
               'alignment', 'class_counts_train_only', 'span_positive_weight_train_only', 'environment',
               'code_sha256', 'updates_per_epoch')


def configurations(master, create=False):
    if (master['arms'] != ARMS or master['seeds'] != [42, 2024, 3407]
            or master['max_new_full_runs'] != 6 or master['max_worker_seconds'] != 108000
            or master['test_evaluation_allowed'] or master['reference_config'] != REFERENCE
            or master['output_dir'] != 'experiments/linear_span_v1'
            or master['smoke_output_dir'] != 'experiments/linear_span_smoke_v1'):
        raise ValueError('Locked experiment scope changed')
    base = read_json(ROOT / REFERENCE)
    configs, paths = {}, {}
    for arm, weight in ARMS.items():
        config = dict(base, experiment_id=master['experiment_id'] + '_' + arm,
                      linear_span_arm=arm, reference_config=REFERENCE, variants=['mean_span'],
                      span_loss_weight=weight, output_dir=master['output_dir'] + '/' + arm,
                      smoke_output_dir=master['smoke_output_dir'] + '/' + arm)
        validate_config(config)
        path = ROOT / master['output_dir'] / 'resolved_configs' / f'{arm}.json'
        if create:
            immutable_json(path, config)
        if read_json(path) != config:
            raise ValueError('Resolved config mismatch')
        configs[arm], paths[arm] = config, path
    return configs, paths


def preflight(master):
    configs, paths = configurations(master, create=True)
    previous = ROOT / 'experiments/native_baselines_v1'
    old = read_json(previous / 'suite_lock.json')
    summary = read_json(previous / 'suite_summary.json')
    if not summary['complete'] or summary['test_loaded'] or summary['completed_runs'] != 6:
        raise ValueError('Previous baseline suite incomplete')
    analysis_path = ROOT / 'audits/native_baselines_analysis_v1/analysis.json'
    analysis = read_json(analysis_path)
    if analysis['test_loaded'] or set(analysis['summary']) != {'phobert_linear', 'visobert_linear', 'm0', 'ms'}:
        raise ValueError('Baseline analysis required')
    hashes = dict(old['input_sha256'])
    hashes.update(analysis['input_sha256'])
    files = [MASTER, ROOT / master['protocol'], analysis_path, previous / 'suite_lock.json',
             previous / 'suite_summary.json', *paths.values(), *[ROOT / p for p in (*code_hashes(), *OWN)]]
    hashes.update({str(p): sha256(p) for p in files})
    verify_hashes(hashes)
    environment = {p: importlib.metadata.version(p) for p in PACKAGES}
    if any(old['environment'][p] != v for p, v in environment.items()):
        raise ValueError('Frozen package versions changed')
    audits, free = {}, resources(configs['l0'])
    for smoke in (False, True):
        views, fingerprints, datasets, audit = load_data(effective_config(configs['l0'], smoke))
        if not all(torch.bincount(datasets['train'].values['main_labels'], minlength=3) > 0):
            raise ValueError('Missing class in training cohort')
        if not smoke and [len(views[s]) for s in ('train', 'dev')] != [16913, 2120]:
            raise ValueError('Native cohort changed')
        audits['smoke' if smoke else 'full'] = {'fingerprints': fingerprints, 'alignment': audit}
    out = ROOT / master['output_dir']
    lock = {'master': master, 'input_sha256': hashes, 'code_sha256': code_hashes(),
            'environment': environment, 'audits': audits, 'test_loaded': False}
    immutable_json(out / 'suite_lock.json', lock)
    write_json(out / 'readiness.json', {'lock_sha256': sha256(out / 'suite_lock.json'),
               'resources': free, 'test_loaded': False, 'created_at': now()})
    print(json.dumps({'preflight': 'passed', 'resources': free}), flush=True)


def load_lock(master):
    configs, paths = configurations(master)
    lock = read_json(ROOT / master['output_dir'] / 'suite_lock.json')
    if (lock['master'] != master or lock['code_sha256'] != code_hashes() or lock['test_loaded']
            or lock['environment'] != {p: importlib.metadata.version(p) for p in PACKAGES}):
        raise ValueError('Frozen runtime/scope changed')
    verify_hashes(lock['input_sha256'])
    return configs, paths, lock


def compare_pair(left, right):
    if any(left[k] != right[k] for k in PAIR_FIELDS):
        raise ValueError('Matched initialization/graph/data/runtime mismatch')
    allowed = {'experiment_id', 'linear_span_arm', 'span_loss_weight', 'output_dir', 'smoke_output_dir'}
    differences = {k for k in left['config'] if left['config'][k] != right['config'][k]}
    if differences - allowed or left['config']['span_loss_weight'] != 0 or right['config']['span_loss_weight'] != 0.1:
        raise ValueError('Unexpected paired config difference')


def metadata_mismatches(actual, expected):
    # JSON object keys are strings, including integer class IDs in fresh audits.
    serialized_expected = json.loads(json.dumps(expected))
    return [key for key, value in serialized_expected.items() if actual.get(key) != value]


def validate_run(folder, path, config, seed, smoke, lock, recovery=False):
    meta, result, history = [read_json(folder / name) for name in ('metadata.json', 'result.json', 'history.json')]
    effective = effective_config(config, smoke)
    views, fingerprints, _, audit = load_data(effective)
    expected = {'config_sha256': sha256(path), 'code_sha256': lock['code_sha256'],
                'linear_span_arm': config['linear_span_arm'], 'variant': 'mean_span', 'seed': seed,
                'smoke_only': smoke, 'recovery_smoke': recovery, 'test_loaded': False, 'config': effective,
                'subset_fingerprints': fingerprints, 'environment': lock['environment'], 'alignment': audit,
                'native_bundle_sha256': config['native_bundle_sha256'],
                'data_manifest_sha256': sha256(ROOT / config['data_dir'] / 'manifest.json')}
    mismatches = metadata_mismatches(meta, expected)
    if mismatches:
        raise ValueError(f'Metadata differs from locked configuration: {mismatches}')
    if (result['test_loaded'] or result['smoke_only'] != smoke or result['seed'] != seed
            or result['linear_span_arm'] != config['linear_span_arm'] or result['variant'] != 'mean_span'
            or result['updates_completed'] != meta['updates_per_epoch'] * effective['epochs']):
        raise ValueError('Incomplete or unexpected run')
    if [r['epoch'] for r in history] != list(range(1, effective['epochs'] + 1)):
        raise ValueError('Incomplete history')
    best = max(history, key=lambda r: r['primary_dev']['macro_f1'])
    if best['epoch'] != result['best_epoch'] or best['primary_dev'] != result['primary_dev']:
        raise ValueError('Selected checkpoint differs')
    for name, expected_hash in (('best_model.pt', result['selected_model_sha256']),
                                ('dev_predictions.jsonl', result['dev_predictions_sha256']),
                                ('span_dev_predictions.jsonl', result['native_span_dev']['prediction_sha256'])):
        if sha256(folder / name) != expected_hash:
            raise ValueError('Output checksum mismatch')
    entries = [json.loads(line) for line in (folder / 'dev_predictions.jsonl').read_text().splitlines()]
    validate_probabilities(entries)
    predicted = align_predictions(entries, views['dev'])
    verify_score(metrics([r['main_label'] for r in views['dev']], predicted), result['primary_dev'])
    records = [json.loads(line) for line in (folder / 'span_dev_predictions.jsonl').read_text().splitlines()]
    validate_span_rows(records, views['dev'])
    if any(result['native_span_dev'][k] != v for k, v in native_span_summary(records).items()):
        raise ValueError('Native span metrics do not reproduce')
    if smoke:
        cp = torch.load(folder / 'last_checkpoint.pt', map_location='cpu', weights_only=True)
        if (cp['update'] != 2 or cp['epoch'] != 2 or not cp['optimizer']['state'] or not cp['rng']['cuda']
                or cp['identity']['config_sha256'] != sha256(path)):
            raise ValueError('Recovery checkpoint incomplete')
    else:
        small = read_json(ROOT / config['smoke_output_dir'] / 'mean_span_seed42/metadata.json')
        if meta['parameters'] != small['parameters'] or (seed == 42 and meta['initial_model_state_sha256'] != small['initial_model_state_sha256']):
            raise ValueError('Full initialization/graph differs from smoke')
    return meta, result


def summarize(master, dest, completed, smoke, lock_hash, recovery_verified=False):
    runs = {}
    for arm, seed, folder, result in completed:
        runs.setdefault(arm, {})[str(seed)] = flatten(result, folder / 'span_dev_predictions.jsonl')
    report = {'complete': len(completed) == (2 if smoke else 6) and (not smoke or recovery_verified),
              'completed_runs': len(completed), 'total_runs': 2 if smoke else 6,
              'smoke_only': smoke, 'test_loaded': False, 'lock_sha256': lock_hash,
              'recovery_verified': recovery_verified, 'summary': {a: aggregate(v) for a, v in runs.items()},
              'paired_ls_minus_l0': compare_results(runs.get('ls', {}), runs.get('l0', {}), master['seeds']), 'updated_at': now()}
    write_json(dest / 'suite_summary.json', report)
    lines = ['# Matched Linear/Span Development', '', f"Validated new runs: {len(completed)}/{report['total_runs']}.",
             'Smoke only.' if smoke else 'Dev-selected paired seeds; no test evaluation.', '',
             '| Arm | Seeds | Macro-F1 mean | Sample SD | OFF recall | HATE recall |', '|---|---|---:|---:|---:|---:|']
    for arm, s in report['summary'].items():
        v = s['macro_f1']
        sd = f"{v['sample_sd']:.4f}" if v['sample_sd'] is not None else 'NA'
        lines.append(f"| {arm} | {','.join(v['by_seed'])} | {v['mean']:.4f} | {sd} | {s['offensive_recall']['mean']:.4f} | {s['hate_recall']['mean']:.4f} |")
    lines += ['', 'Wait for complete paired seeds. The screen is a development rule, not statistical significance.',
              'L0 span predictions come from an unsupervised head. Both arms share graph and initialization.']
    (dest / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


class RequestedPause(Exception):
    pass


def queue(master, smoke):
    if other_workers():
        raise RuntimeError('Another journal worker is active')
    out = ROOT / master['output_dir']
    if (out / 'STOP_REQUESTED').exists():
        raise RuntimeError('Clear stop marker only after user requests resume')
    configs, paths, lock = load_lock(master)
    lock_hash = sha256(out / 'suite_lock.json')
    if read_json(out / 'readiness.json')['lock_sha256'] != lock_hash:
        raise ValueError('Matching preflight required')
    if not smoke:
        small = read_json(ROOT / master['smoke_output_dir'] / 'suite_summary.json')
        if not small['complete'] or not small['recovery_verified'] or small['lock_sha256'] != lock_hash:
            raise ValueError('Both smokes and exact recovery probe must pass')
    guard = out / 'active_queue.lock'
    if guard.exists():
        if psutil.pid_exists(read_json(guard)['pid']):
            raise RuntimeError('Supervisor already active')
        guard.unlink()
    with guard.open('x') as stream:
        json.dump({'pid': os.getpid()}, stream)
    dest = ROOT / master['smoke_output_dir' if smoke else 'output_dir']
    dest.mkdir(parents=True, exist_ok=True)
    ledger_path = out / 'budget_ledger.json'
    ledger = read_json(ledger_path) if ledger_path.exists() else {'charged_seconds': 0.0, 'attempts': [], 'active': None, 'full_slots_started': []}
    recover_budget(ledger, time.time())
    write_json(ledger_path, ledger)
    state = {'state': 'starting', 'pid': os.getpid(), 'completed_runs': 0, 'total_runs': 2 if smoke else 6,
             'smoke_only': smoke, 'test_loaded': False}
    completed, child, awake = [], None, False

    def update(**fields):
        state.update(fields, updated_at=now(), preventing_system_sleep=awake)
        write_json(dest / 'queue_state.json', state)

    def worker(arm, seed, folder, extra=(), allowed_code=0):
        nonlocal child
        if (out / 'STOP_REQUESTED').exists():
            raise RequestedPause('User requested pause')
        resources(configs[arm])
        require_budget(ledger, master['max_worker_seconds'])
        slot = f'{arm}:{seed}'
        if not smoke and slot not in ledger['full_slots_started']:
            if len(ledger['full_slots_started']) >= 6:
                raise RuntimeError('Full slots exhausted')
            ledger['full_slots_started'].append(slot)
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', '-m', 'src.train_linear_span', '--config', str(paths[arm]), '--seed', str(seed)]
        if smoke:
            command.append('--smoke')
        command.extend(extra)
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
                   TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
        started = time.monotonic()
        ledger['active'] = {'arm': arm, 'seed': seed, 'smoke': smoke, 'extra': list(extra), 'started_unix': time.time(), 'seconds': 0.0}
        write_json(ledger_path, ledger)
        with (folder / 'console.log').open('a', encoding='utf-8') as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            update(state='running', current={'arm': arm, 'seed': seed}, child_pid=child.pid)
            requested_at = None
            while child.poll() is None:
                elapsed = time.monotonic() - started
                ledger['active']['seconds'] = elapsed
                write_json(ledger_path, ledger)
                update(worker_seconds=elapsed, charged_worker_seconds=ledger['charged_seconds'] + elapsed)
                if ledger['charged_seconds'] + elapsed >= master['max_worker_seconds']:
                    raise RuntimeError('Worker-time budget exhausted')
                if (out / 'STOP_REQUESTED').exists():
                    requested_at = requested_at or time.monotonic()
                    update(state='waiting_for_checkpointed_stop')
                    if time.monotonic() - requested_at > 300:
                        raise RequestedPause('Stop timeout; retaining last atomic checkpoint')
                time.sleep(3)
            code = child.returncode
            child = None
        elapsed = time.monotonic() - started
        ledger['attempts'].append(dict(ledger['active'], seconds=elapsed, returncode=code))
        ledger['charged_seconds'] += elapsed
        ledger['active'] = None
        write_json(ledger_path, ledger)
        if code == 75 and allowed_code != 75:
            raise RequestedPause('Worker saved checkpoint and stopped')
        if code != allowed_code:
            raise RuntimeError(f'Worker exited{code}; see {folder / "console.log"}')

    try:
        if os.name == 'nt':
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError('Sleep prevention failed')
        summarize(master, dest, completed, smoke, lock_hash)
        for seed in ([42] if smoke else master['seeds']):
            pair = {}
            for arm, config in configs.items():
                update(state='validating_inputs', current={'arm': arm, 'seed': seed}, child_pid=None)
                load_lock(master)
                if (out / 'STOP_REQUESTED').exists():
                    raise RequestedPause('User requested pause')
                folder = dest / arm / f'mean_span_seed{seed}'
                if not (folder / 'result.json').exists():
                    worker(arm, seed, folder)
                update(state='validating_run', child_pid=None)
                pair[arm], result = validate_run(folder, paths[arm], config, seed, smoke, lock)
                load_lock(master)
                if arm == 'ls':
                    compare_pair(pair['l0'], pair['ls'])
                completed.append((arm, seed, folder, result))
                summarize(master, dest, completed, smoke, lock_hash)
                update(completed_runs=len(completed))
        if smoke:
            folder = dest / 'l0/mean_span_seed42_recovery'
            probe = folder / 'last_checkpoint.pt'
            if not probe.exists():
                worker('l0', 42, folder, ('--recovery-smoke', '--stop-after-one-update'), 75)
            if not (folder / 'result.json').exists():
                checkpoint = torch.load(probe, map_location='cpu', weights_only=True)
                if checkpoint['update'] != 1 or checkpoint['next_batch'] != 8:
                    raise ValueError('Recovery smoke must stop after first optimizer update')
                del checkpoint
                worker('l0', 42, folder, ('--recovery-smoke',))
            _, recovered = validate_run(folder, paths['l0'], configs['l0'], 42, True, lock, recovery=True)
            original = dest / 'l0/mean_span_seed42'
            left = torch.load(original / 'best_model.pt', map_location='cpu', weights_only=True)
            right = torch.load(folder / 'best_model.pt', map_location='cpu', weights_only=True)
            if left.keys() != right.keys() or any(not torch.equal(left[k], right[k]) for k in left):
                raise ValueError('Recovery changed final model tensors')
            if sha256(original / 'dev_predictions.jsonl') != recovered['dev_predictions_sha256'] or recovered['resume_count'] != 1:
                raise ValueError('Recovery predictions/state do not match')
            write_json(dest / 'recovery_verification.json', {'passed': True, 'bitwise_model_equality': True,
                       'prediction_hash_equal': True, 'resume_count': 1, 'lock_sha256': lock_hash})
            del left, right
        summarize(master, dest, completed, smoke, lock_hash, recovery_verified=smoke)
        update(state='complete', current=None, child_pid=None)
    except BaseException as error:
        if child is not None and child.poll() is None:
            stop_worker(child)
        if ledger.get('active'):
            elapsed = max(ledger['active']['seconds'], time.time() - ledger['active']['started_unix'])
            ledger['attempts'].append(dict(ledger['active'], seconds=elapsed, error=str(error)))
            ledger['charged_seconds'] += elapsed
            ledger['active'] = None
            write_json(ledger_path, ledger)
        update(state='paused' if isinstance(error, RequestedPause) else 'failed', error=str(error), child_pid=None)
        if not isinstance(error, RequestedPause):
            raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            awake = False
        update()
        guard.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--preflight', action='store_true')
    phase.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    master = read_json(MASTER)
    preflight(master) if args.preflight else queue(master, args.smoke)


if __name__ == '__main__':
    main()
