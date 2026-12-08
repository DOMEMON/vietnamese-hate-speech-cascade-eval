"""Bounded nine-run supervisor; preflight and all smoke/recovery gates required."""
from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.boundary_contrast import MASTER, ARMS, effective_config, load_data
from src.train_boundary_contrast import CODE_FILES, PACKAGES, code_hashes
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.analyze_content_controls import verify_score
from tools.prepare_content_controls import immutable_json
from tools.run_native_baselines import validate_probabilities
from tools.run_native_span_weight import resources, verify_hashes, other_workers, stop_worker
from tools.run_vicorpreviews_native import now

OWN = ('tools/run_boundary_contrast.py', 'tools/start_boundary_contrast.ps1',
       'tools/boundary_contrast_status.py', 'tests/test_boundary_contrast.py')


def validate_scope(master):
    if (master['arms'] != list(ARMS) or master['seeds'] != [42, 2024, 3407]
            or master['max_new_full_runs'] != 9 or master['max_worker_seconds'] != 172800
            or master['test_evaluation_allowed'] or master['output_dir'] != 'experiments/boundary_contrast_v1'
            or master['smoke_output_dir'] != 'experiments/boundary_contrast_smoke_v1'
            or master['queue_size'] != 512 or master['negative_count'] != 16
            or master['queue_warmup'] != 128 or master['temperature'] != .07
            or master['momentum'] != .999 or master['contrastive_weight'] != .1
            or master['smoke_train_rows'] != 160 or master['smoke_dev_rows'] != 24
            or master['recovery_stop_update'] != 9):
        raise ValueError('Experiment differs from the declared bounded protocol')


def load_lock(master):
    validate_scope(master)
    lock = read_json(ROOT / master['output_dir'] / 'suite_lock.json')
    if (lock['master'] != master or lock['code_sha256'] != code_hashes()
            or lock['environment'] != {p: importlib.metadata.version(p) for p in PACKAGES}):
        raise ValueError('Scope/code/runtime mismatch')
    verify_hashes(lock['input_sha256'])
    return lock


def preflight(master):
    validate_scope(master)
    old = read_json(ROOT / 'experiments/linear_span_v1/suite_lock.json')
    verify_hashes(old['input_sha256'])
    # Keep provenance verification above, but do not rehash unused trained models in every worker.
    hashes = {p: h for p, h in old['input_sha256'].items()
              if Path(p).suffix == '.py' or 'models--vinai--phobert-base' in p}
    if not any('models--vinai--phobert-base' in p for p in hashes):
        raise ValueError('Pinned encoder cache is not present in historical provenance')
    base = read_json(ROOT / master['reference_config'])
    bundle = read_json(ROOT / base['native_bundle'])
    files = [MASTER, ROOT / master['protocol'], ROOT / master['reference_config'], ROOT / base['native_bundle'],
             ROOT / base['data_dir'] / 'manifest.json', *[ROOT / base['data_dir'] / f'{s}.jsonl' for s in ('train', 'dev')],
             *[ROOT / bundle['tensors'][s]['path'] for s in ('train', 'dev')],
             *[ROOT / p for p in (*CODE_FILES, *OWN)],
             *list((ROOT / 'reference/literature/20261024_lahn').iterdir())]
    hashes.update({str(p): sha256(p) for p in files})
    audits = {}
    for smoke in (False, True):
        views, fp, _, audit, _, _ = load_data(master, smoke)
        if not smoke and [len(views[s]) for s in ('train', 'dev')] != [16913, 2120]:
            raise ValueError('Native cohort changed')
        audits['smoke' if smoke else 'full'] = {'fingerprints': fp, 'alignment': audit}
    free = resources(effective_config(master))
    environment = {p: importlib.metadata.version(p) for p in PACKAGES}
    if environment != old['environment']:
        raise ValueError('Historical packages changed')
    lock = {'master': master, 'input_sha256': hashes, 'code_sha256': code_hashes(), 'environment': environment,
            'audits': audits, 'test_loaded': False, 'human_review_status': 'pending; native gold unchanged'}
    out = ROOT / master['output_dir']
    immutable_json(out / 'suite_lock.json', lock)
    write_json(out / 'readiness.json', {'lock_sha256': sha256(out / 'suite_lock.json'), 'resources': free,
                                     'test_loaded': False, 'created_at': now()})
    print(json.dumps({'preflight': 'passed', 'resources': free, 'audit': audits}), flush=True)


def validate_run(folder, master, arm, seed, smoke, lock, recovery=False):
    metadata, result, history = [read_json(folder / f'{n}.json') for n in ('metadata', 'result', 'history')]
    config = effective_config(master, smoke)
    expected = {'lock_sha256': sha256(ROOT / master['output_dir'] / 'suite_lock.json'),
                'code_sha256': code_hashes(), 'config': config, 'arm': arm, 'seed': seed,
                'smoke_only': smoke, 'recovery': recovery, 'environment': lock['environment'], 'test_loaded': False,
                'subset_fingerprints': lock['audits']['smoke' if smoke else 'full']['fingerprints'],
                'alignment': lock['audits']['smoke' if smoke else 'full']['alignment']}
    expected = json.loads(json.dumps(expected))
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError('Run metadata does not reproduce locked identity')
    if any(result.get(k) != expected[k] for k in ('lock_sha256', 'arm', 'seed', 'smoke_only', 'recovery', 'test_loaded')):
        raise ValueError('Result identity mismatch')
    if result['updates_completed'] != metadata['updates_per_epoch'] * config['epochs']:
        raise ValueError('Incomplete training')
    if [r['epoch'] for r in history] != list(range(1, config['epochs'] + 1)):
        raise ValueError('Incomplete epoch history')
    selected = max(history, key=lambda r: r['primary_dev']['macro_f1'])
    if result['best_epoch'] != selected['epoch'] or result['primary_dev'] != selected['primary_dev']:
        raise ValueError('Checkpoint selection mismatch')
    if result['selected_model_file'] != f"model_epoch{result['best_epoch']}.pt":
        raise ValueError('Unexpected selected-model path')
    if sha256(folder / result['selected_model_file']) != result['selected_model_sha256']:
        raise ValueError('Selected model checksum changed')
    predictions = folder / 'dev_predictions.jsonl'
    if sha256(predictions) != result['dev_predictions_sha256']:
        raise ValueError('Prediction checksum changed')
    entries = [json.loads(line) for line in predictions.read_text().splitlines()]
    validate_probabilities(entries)
    views, _, _, _, _, _ = load_data(master, smoke)
    pred = align_predictions(entries, views['dev'])
    verify_score(metrics([r['main_label'] for r in views['dev']], pred), result['primary_dev'])
    if result['diagnostics']['contrastive_anchor_observations'] <= 0:
        raise ValueError('Contrastive path was never exercised')
    if metadata['initial_model_state_sha256'] != metadata['initial_teacher_state_sha256']:
        raise ValueError('Teacher initialization differs')
    return metadata, result


def compare_metadata(left, right):
    for k in ('initial_model_state_sha256', 'parameters', 'class_counts_train_only', 'subset_fingerprints',
              'alignment', 'environment', 'config', 'updates_per_epoch', 'code_sha256'):
        if left[k] != right[k]:
            raise ValueError(f'Matched controls differ: {k}')


def summarize(master, destination, completed, smoke, recovery=False):
    summary = {}
    for arm in ARMS:
        runs = {str(s): r['primary_dev']['macro_f1'] for a, s, r in completed if a == arm}
        if runs:
            summary[arm] = {'by_seed': runs, 'mean': statistics.mean(runs.values()),
                            'sample_sd': statistics.stdev(runs.values()) if len(runs) > 1 else None}
    full = len(completed) == (3 if smoke else 9)
    screen = None
    if full and not smoke:
        index = {(a, s): r['primary_dev'] for a, s, r in completed}
        contrasts = {}
        rules = master['screen']
        for control in ('r0', 'r1'):
            delta = [index['r2', s]['macro_f1'] - index[control, s]['macro_f1'] for s in master['seeds']]
            contrasts[control] = {'deltas': delta, 'mean': statistics.mean(delta), 'wins': sum(v > 0 for v in delta)}
        crossings = lambda a: statistics.mean(index[a, s]['confusion_matrix'][0][1] + index[a, s]['confusion_matrix'][1][0] for s in master['seeds'])
        recall_delta = {str(c): statistics.mean(index['r2', s]['per_class'][c]['recall'] - index['r0', s]['per_class'][c]['recall'] for s in master['seeds']) for c in range(3)}
        reduction = 1 - crossings('r2') / crossings('r0') if crossings('r0') else 0.
        passed = (all(v['mean'] >= rules['macro_gain_vs_both'] and v['wins'] >= rules['wins_vs_both'] for v in contrasts.values())
                  and reduction >= rules['clean_off_error_reduction_vs_r0']
                  and -recall_delta['0'] <= rules['max_clean_fpr_increase']
                  and min(recall_delta['1'], recall_delta['2']) >= -rules['max_off_hate_recall_drop'])
        screen = {'passed': passed, 'contrasts': contrasts, 'clean_off_error_reduction': reduction,
                  'recall_deltas_vs_r0': recall_delta, 'statistical_significance_claim': False,
                  'next': 'Review full results; no automatic further training'}
    write_json(destination / 'suite_summary.json', {
        'complete': full and (not smoke or recovery), 'completed_runs': len(completed), 'total_runs': 3 if smoke else 9,
        'summary': summary, 'screen': screen, 'smoke_only': smoke, 'recovery_verified': recovery,
        'test_loaded': False, 'lock_sha256': sha256(ROOT / master['output_dir'] / 'suite_lock.json'), 'updated_at': now()})


class Pause(Exception):
    pass


def queue(master, smoke=False):
    if other_workers():
        raise RuntimeError('Another journal worker or queue is active')
    lock = load_lock(master)
    out = ROOT / master['output_dir']
    destination = ROOT / master['smoke_output_dir' if smoke else 'output_dir']
    destination.mkdir(parents=True, exist_ok=True)
    if (out / 'STOP_REQUESTED').exists():
        raise RuntimeError('Pause marker exists; only clear after explicit resume')
    if not smoke:
        small = read_json(ROOT / master['smoke_output_dir'] / 'suite_summary.json')
        if not small['complete'] or not small['recovery_verified'] or small['lock_sha256'] != sha256(out / 'suite_lock.json'):
            raise ValueError('All three smokes and both stochastic-arm recovery probes required')
    guard = out / 'active_queue.lock'
    if guard.exists():
        if psutil.pid_exists(read_json(guard)['pid']):
            raise RuntimeError('Existing supervisor is active')
        guard.unlink()
    with guard.open('x') as f:
        json.dump({'pid': os.getpid()}, f)
    ledger_path = out / 'budget_ledger.json'
    ledger = read_json(ledger_path) if ledger_path.exists() else {'charged_seconds': 0., 'attempts': [], 'slots': [], 'active': None}
    if ledger['active']:
        # Charge observed runtime plus poll slack, not time spent powered off.
        charge = ledger['active']['seconds'] + 5
        ledger['charged_seconds'] += charge
        ledger['attempts'].append(dict(ledger['active'], seconds=charge, interrupted=True))
        ledger['active'] = None
    write_json(ledger_path, ledger)
    completed, child, awake = [], None, False
    state = {'state': 'starting', 'pid': os.getpid(), 'completed_runs': 0, 'total_runs': 3 if smoke else 9,
             'smoke_only': smoke, 'test_loaded': False}

    def update(**kwargs):
        state.update(kwargs, updated_at=now(), preventing_system_sleep=awake)
        write_json(destination / 'queue_state.json', state)

    def worker(arm, seed, folder, extra=(), expected=0):
        nonlocal child
        if (out / 'STOP_REQUESTED').exists():
            raise Pause('User requested checkpointed pause')
        load_lock(master)
        resources(effective_config(master))
        if ledger['charged_seconds'] >= master['max_worker_seconds']:
            raise RuntimeError('Worker budget exhausted')
        slot = f'{arm}:{seed}'
        if not smoke and slot not in ledger['slots']:
            if len(ledger['slots']) >= master['max_new_full_runs']:
                raise RuntimeError('Nine-run budget exhausted')
            ledger['slots'].append(slot)
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', '-m', 'src.train_boundary_contrast', '--arm', arm, '--seed', str(seed)]
        if smoke:
            command.append('--smoke')
        command.extend(extra)
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
                   TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
        started = time.monotonic()
        ledger['active'] = {'arm': arm, 'seed': seed, 'smoke': smoke, 'extra': list(extra), 'seconds': 0.}
        write_json(ledger_path, ledger)
        with (folder / 'console.log').open('a', encoding='utf-8') as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            update(state='running', current={'arm': arm, 'seed': seed, 'recovery': '--recovery' in extra}, child_pid=child.pid)
            requested = None
            while child.poll() is None:
                ledger['active']['seconds'] = time.monotonic() - started
                write_json(ledger_path, ledger)
                update(worker_seconds=ledger['active']['seconds'], charged_worker_seconds=ledger['charged_seconds'] + ledger['active']['seconds'])
                if state['charged_worker_seconds'] >= master['max_worker_seconds']:
                    raise RuntimeError('Worker runtime limit reached')
                if (out / 'STOP_REQUESTED').exists():
                    requested = requested or time.monotonic()
                    update(state='waiting_for_checkpointed_stop')
                    if time.monotonic() - requested > 300:
                        raise Pause('Stop timeout; retain last atomic checkpoint')
                time.sleep(3)
            code, child = child.returncode, None
        ledger['active']['seconds'] = time.monotonic() - started
        ledger['attempts'].append(dict(ledger['active'], returncode=code))
        ledger['charged_seconds'] += ledger['active']['seconds']
        ledger['active'] = None
        write_json(ledger_path, ledger)
        if code == 75 and expected != 75:
            raise Pause('Worker saved checkpoint')
        if code != expected:
            raise RuntimeError(f'Worker exited {code}; see {folder / "console.log"}')

    try:
        if os.name == 'nt':
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError('Cannot prevent automatic sleep')
        summarize(master, destination, completed, smoke)
        for seed in ([42] if smoke else master['seeds']):
            reference = None
            for arm in ARMS:
                folder = destination / arm / f'seed{seed}'
                if not (folder / 'result.json').exists():
                    worker(arm, seed, folder)
                update(state='validating', child_pid=None)
                meta, result = validate_run(folder, master, arm, seed, smoke, lock)
                if reference is not None:
                    compare_metadata(reference, meta)
                reference = meta
                completed.append((arm, seed, result))
                summarize(master, destination, completed, smoke)
                update(completed_runs=len(completed))
        if smoke:
            checks = {}
            for arm in ('r1', 'r2'):
                folder = destination / arm / 'seed42_recovery'
                checkpoint = folder / 'last_checkpoint.pt'
                if not checkpoint.exists():
                    worker(arm, 42, folder, ('--recovery', '--stop-update', str(master['recovery_stop_update'])), 75)
                if not (folder / 'result.json').exists():
                    state_probe = torch.load(checkpoint, map_location='cpu', weights_only=True)
                    if state_probe['update'] != 9 or state_probe['diagnostics']['contrastive_anchor_observations'] <= 0:
                        raise ValueError('Recovery must pause after contrastive loss has activated')
                    del state_probe
                    worker(arm, 42, folder, ('--recovery',))
                _, recovered = validate_run(folder, master, arm, 42, True, lock, True)
                original = destination / arm / 'seed42'
                a = torch.load(original / 'last_checkpoint.pt', map_location='cpu', weights_only=True)
                b = torch.load(checkpoint, map_location='cpu', weights_only=True)
                for section in ('model', 'teacher', 'queue'):
                    if a[section].keys() != b[section].keys() or any(not torch.equal(a[section][k], b[section][k]) for k in a[section]):
                        raise ValueError(f'Exact recovery mismatch in {arm}/{section}')
                if (not torch.equal(a['sampling_rng'], b['sampling_rng'])
                        or sha256(original / 'dev_predictions.jsonl') != recovered['dev_predictions_sha256']
                        or recovered['resume_count'] != 1 or a['diagnostics'] != b['diagnostics']):
                    raise ValueError('Recovery RNG/predictions/counters mismatch')
                checks[arm] = {'bitwise_model_teacher_queue': True, 'sampling_rng_equal': True,
                               'prediction_files_identical': True, 'resume_count': 1}
                del a, b
            write_json(destination / 'recovery_verification.json', {'passed': True, 'checks': checks})
        summarize(master, destination, completed, smoke, recovery=smoke)
        update(state='complete', current=None, child_pid=None)
    except BaseException as error:
        if child is not None and child.poll() is None:
            stop_worker(child)
        if ledger['active']:
            ledger['charged_seconds'] += ledger['active']['seconds'] + 5
            ledger['attempts'].append(dict(ledger['active'], error=str(error)))
            ledger['active'] = None
            write_json(ledger_path, ledger)
        update(state='paused' if isinstance(error, Pause) else 'failed', error=str(error), child_pid=None)
        if not isinstance(error, Pause):
            raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            awake = False
        update()
        guard.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    master = read_json(MASTER)
    preflight(master) if args.preflight else queue(master, args.smoke)


if __name__ == '__main__':
    main()
