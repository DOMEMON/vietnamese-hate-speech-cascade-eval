"""Bounded frozen-feature extraction, three matched readouts, and resumable queue."""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from sklearn.metrics import log_loss
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.frozen_evidence import ARMS, FEATURE_KEYS, design, fit_head, normalization, replay_head, representations
from src.linear_span import LinearSpan, load_data
from src.train import autocast, scores
from src.train_full import atomic_save
from src.train_linear_span import model_fingerprint
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.analyze_content_controls import verify_score
from tools.analyze_aux_ablation import metrics
from tools.prepare_content_controls import immutable_json
from tools.run_linear_span import MASTER as SOURCE_MASTER, load_lock as source_lock, validate_run as source_validate
from tools.run_native_span_weight import aggregate, compare_results, other_workers, resources, stop_worker, verify_hashes

MASTER = ROOT / 'configs/frozen_evidence_probe_v1.json'
OWN = ('src/frozen_evidence.py', 'tools/run_frozen_evidence_probe.py', 'tools/start_frozen_evidence_probe.ps1',
       'tests/test_frozen_evidence.py', 'configs/frozen_evidence_probe_v1.json',
       'protocols/11_frozen_evidence_probe_v1_20261024.md')
PACKAGES = ('torch', 'transformers', 'tokenizers', 'pyvi', 'scikit-learn', 'numpy', 'scipy', 'threadpoolctl')


def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def root_config():
    c = read_json(MASTER)
    if (c['model_seeds'] != [42, 2024, 3407] or c['arms'] != list(ARMS)
            or c['source_dir'] != 'experiments/linear_span_v1' or c['batch_size'] != 4
            or c['chunk_rows'] != 128 or c['smoke_chunk_rows'] != 8 or c['permutation_seed'] != 241024
            or c['max_worker_seconds'] != 7200 or c['max_head_seconds'] != 300
            or c['test_evaluation_allowed'] or c['output_dir'] != 'experiments/frozen_evidence_probe_v1'
            or c['smoke_output_dir'] != 'experiments/frozen_evidence_probe_smoke_v1'
            or c['logistic'] != {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 500, 'tol': .0001,
                                 'class_weight': None, 'random_state': 0}):
        raise ValueError('Fixed probe scope changed')
    return c


def preflight(c):
    configs, paths, old = source_lock(read_json(SOURCE_MASTER))
    source = ROOT / c['source_dir']
    if not read_json(source / 'suite_summary.json')['complete']:
        raise ValueError('Complete LS sources required')
    # Historical inputs are verified once above; runtime checks track actual probe dependencies.
    hashes = {p: h for p, h in old['input_sha256'].items()
              if ('data/processed/vicorpreviews_native_v1/' in p.replace('\\', '/')
                  or 'models--vinai--phobert-base/' in p.replace('\\', '/'))}
    files = [ROOT / p for p in (*OWN, *old['code_sha256'])]
    files += [source / 'suite_lock.json', source / 'suite_summary.json', paths['ls'],
              ROOT / 'audits/linear_span_analysis_v1/analysis.json', ROOT / 'tools/run_linear_span.py',
              ROOT / 'audits/persistent_errors_20261024/analysis.json', ROOT / 'tools/prepare_persistent_error_review.py',
              ROOT / 'tools/run_native_span_weight.py', ROOT / 'tools/prepare_content_controls.py',
              ROOT / 'tools/analyze_content_controls.py', ROOT / 'tools/analyze_aux_ablation.py']
    selected = {}
    for seed in c['model_seeds']:
        folder = source / 'ls' / f'mean_span_seed{seed}'
        meta, result = source_validate(folder, paths['ls'], configs['ls'], seed, False, old)
        selected[str(seed)] = {'directory': str(folder.relative_to(ROOT)),
                               'model_sha256': result['selected_model_sha256'],
                               'best_epoch': result['best_epoch'], 'parameters': meta['parameters']}
        files.extend(folder / name for name in ('best_model.pt', 'result.json', 'metadata.json',
                                                'history.json', 'dev_predictions.jsonl'))
    hashes.update({str(p): sha256(p) for p in files})
    verify_hashes(hashes)
    audits = {}
    for smoke in (False, True):
        config = dict(configs['ls'], train_limit=24 if smoke else 0, dev_limit=12 if smoke else 0)
        views, fingerprints, datasets, audit = load_data(config)
        if not smoke and [len(views[s]) for s in ('train', 'dev')] != [16913, 2120]:
            raise ValueError('Unexpected full cohort')
        if set(datasets['train'].values['main_labels'].tolist()) != {0, 1, 2}:
            raise ValueError('Missing train class')
        audits['smoke' if smoke else 'full'] = {'fingerprints': fingerprints, 'alignment': audit}
    tokenizer = AutoTokenizer.from_pretrained(configs['ls']['model_name'], revision=configs['ls']['model_revision'],
                                             local_files_only=True, use_fast=False)
    special = [tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id]
    if any(type(i) is not int for i in special) or len(set(special)) != 3:
        raise ValueError('Unexpected source special-token contract')
    hidden_size = AutoConfig.from_pretrained(configs['ls']['model_name'], revision=configs['ls']['model_revision'], local_files_only=True).hidden_size
    lock = {'config': c, 'source_config': configs['ls'], 'sources': selected, 'special_ids': special, 'hidden_size': hidden_size,
            'input_sha256': hashes, 'audits': audits, 'test_loaded': False,
            'environment': {p: importlib.metadata.version(p) for p in PACKAGES}}
    free = resources(c)
    immutable_json(ROOT / c['output_dir'] / 'suite_lock.json', lock)
    write_json(ROOT / c['output_dir'] / 'preflight.json', {'passed': True, 'resources': free,
               'lock_sha256': sha256(ROOT / c['output_dir'] / 'suite_lock.json'), 'created_at': stamp()})
    print(json.dumps({'preflight': 'passed', 'resources': free}), flush=True)


def load_lock(c):
    path = ROOT / c['output_dir'] / 'suite_lock.json'
    lock = read_json(path)
    if lock['config'] != c or lock['test_loaded'] or lock['environment'] != {p: importlib.metadata.version(p) for p in PACKAGES}:
        raise ValueError('Frozen scope/environment changed')
    verify_hashes(lock['input_sha256'])
    if read_json(path.parent / 'preflight.json')['lock_sha256'] != sha256(path):
        raise ValueError('Matching preflight required')
    return lock


class Pause(Exception):
    pass


def identity(c, lock, seed, smoke):
    return {'config_sha256': sha256(MASTER), 'lock_sha256': sha256(ROOT / c['output_dir'] / 'suite_lock.json'),
            'model_seed': seed, 'smoke_only': smoke, 'test_loaded': False,
            'source_sha256': lock['sources'][str(seed)]['model_sha256'],
            'hidden_size': lock['hidden_size'],
            'fingerprints': lock['audits']['smoke' if smoke else 'full']['fingerprints']}


def cached_features(folder, expected_identity, split, rows):
    manifest = read_json(folder / 'manifest.json')
    if manifest['identity'] != expected_identity or manifest['split'] != split or manifest['rows'] != rows:
        raise ValueError('Feature cache identity mismatch')
    pieces, offset = {k: [] for k in FEATURE_KEYS}, 0
    for entry in manifest['chunks']:
        path = folder / entry['file']
        if entry['start'] != offset or entry['end'] <= offset or sha256(path) != entry['sha256']:
            raise ValueError('Feature chunk order/checksum mismatch')
        block = torch.load(path, map_location='cpu', weights_only=True)
        if set(block) != set(FEATURE_KEYS):
            raise ValueError('Unexpected cached features')
        for k, value in block.items():
            width = 3 if k == 'native_probs' else expected_identity['hidden_size']
            if value.shape != (entry['end'] - offset, width) or value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError('Malformed cached features')
            pieces[k].append(value)
        offset = entry['end']
    if offset != rows or not manifest['complete']:
        raise ValueError('Feature extraction is incomplete')
    return {k: torch.cat(v).numpy() for k, v in pieces.items()}


def extract(model, dataset, rows, folder, split, ident, c, lock, seed, smoke, progress, stop_first):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'manifest.json'
    manifest = read_json(path) if path.exists() else {'identity': ident, 'split': split, 'rows': len(rows), 'chunks': [], 'complete': False}
    if manifest['identity'] != ident or manifest['rows'] != len(rows) or manifest['split'] != split:
        raise ValueError('Cannot resume changed features')
    offset = 0
    for entry in manifest['chunks']:
        if entry['start'] != offset or entry['end'] <= offset or entry['end'] > len(rows) or sha256(folder / entry['file']) != entry['sha256']:
            raise ValueError('Recorded feature chunk changed')
        offset = entry['end']
    if manifest['complete']:
        return
    limit = c['smoke_chunk_rows'] if smoke else c['chunk_rows']
    stop = ROOT / c['output_dir'] / 'STOP_REQUESTED'
    while offset < len(rows):
        if stop.exists():
            raise Pause('Requested feature pause')
        start = offset
        buffers = {k: [] for k in FEATURE_KEYS}
        while offset < min(start + limit, len(rows)):
            end = min(offset + c['batch_size'], start + limit, len(rows))
            ids = dataset.values['input_ids'][offset:end].to('cuda')
            mask = dataset.values['attention_mask'][offset:end].to('cuda')
            with torch.inference_mode(), autocast(lock['source_config'], torch.device('cuda')):
                hidden = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
                span_logits = model.span_head(hidden)
                native_mask = mask.unsqueeze(-1).to(hidden.dtype)
                native_global = (hidden * native_mask).sum(1) / native_mask.sum(1).clamp_min(1)
                native = model.classifier(model.dropout(native_global))
                values = representations(hidden, span_logits, ids, mask, [r['row_id'] for r in rows[offset:end]],
                                         seed, c['permutation_seed'], lock['special_ids'])
            values['native_probs'] = native.float().softmax(-1)
            for k, value in values.items():
                buffers[k].append(value.cpu())
            offset = end
            if stop.exists():
                break
        file = f'chunk_{start:06d}.pt'
        atomic_save({k: torch.cat(v) for k, v in buffers.items()}, folder / file)
        manifest['chunks'].append({'start': start, 'end': offset, 'file': file, 'sha256': sha256(folder / file)})
        manifest['complete'] = offset == len(rows)
        write_json(path, manifest)
        progress(phase='extracting', split=split, extracted_rows=offset, total_rows=len(rows))
        if stop.exists() or (stop_first and split == 'train' and len(manifest['chunks']) == 1):
            raise Pause('Saved feature chunk and stopped')


def save_npz(path, **arrays):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, path)


def validate_head(folder, features, rows, arm, ident, expected_norm):
    result = read_json(folder / 'result.json')
    if result['identity'] != ident or result['arm'] != arm:
        raise ValueError('Readout identity mismatch')
    if sha256(folder / 'model.npz') != result['model_sha256'] or sha256(folder / 'dev_predictions.jsonl') != result['predictions_sha256']:
        raise ValueError('Readout artifacts changed')
    with np.load(folder / 'model.npz', allow_pickle=False) as m:
        if (m['coefficients'].shape != (3, 2 * ident['hidden_size']) or m['intercept'].shape != (3,)
                or not np.array_equal(m['mean'], expected_norm[0]) or not np.array_equal(m['scale'], expected_norm[1])):
            raise ValueError('Readout parameters/train-only normalization differ')
        probabilities = replay_head(features, arm, m['coefficients'], m['intercept'], m['mean'], m['scale'])
    entries = [json.loads(line) for line in (folder / 'dev_predictions.jsonl').read_text().splitlines()]
    if [e['row_id'] for e in entries] != [r['row_id'] for r in rows] or [e['gold'] for e in entries] != [r['main_label'] for r in rows]:
        raise ValueError('Readout prediction rows differ')
    if not np.allclose(probabilities, [e['probabilities'] for e in entries], rtol=0, atol=1e-10):
        raise ValueError('Stored linear head does not reproduce probabilities')
    if ([e['prediction'] for e in entries] != probabilities.argmax(1).tolist()
            or [e['group_id'] for e in entries] != [r['group_id'] for r in rows]):
        raise ValueError('Readout predicted labels/groups differ')
    verify_score(metrics([r['main_label'] for r in rows], probabilities.argmax(1)), result['primary_dev'])
    return result


def worker(c, seed, smoke, recovery=False, stop_first=False):
    lock = load_lock(c)
    ident = identity(c, lock, seed, smoke)
    base = ROOT / c['smoke_output_dir' if smoke else 'output_dir']
    out = base / (f'seed{seed}_recovery' if recovery else f'seed{seed}')
    out.mkdir(parents=True, exist_ok=True)
    def progress(**fields):
        write_json(out / 'progress.json', dict(fields, updated_at=stamp(), test_loaded=False))
    config = dict(lock['source_config'], train_limit=24 if smoke else 0, dev_limit=12 if smoke else 0)
    views, fp, datasets, _ = load_data(config)
    if fp != ident['fingerprints']:
        raise ValueError('Frozen cohort changed')
    resources(c)
    torch.set_num_threads(4)
    model = LinearSpan(lock['source_config'])
    source = ROOT / lock['sources'][str(seed)]['directory']
    model.load_state_dict(torch.load(source / 'best_model.pt', map_location='cpu', weights_only=True), strict=True)
    model.requires_grad_(False).eval().to('cuda')
    before = model_fingerprint(model)
    torch.cuda.reset_peak_memory_stats()
    try:
        for split in ('train', 'dev'):
            extract(model, datasets[split], views[split], out / f'{split}_features', split, ident, c, lock, seed, smoke, progress, stop_first)
    except Pause as error:
        progress(phase='paused', reason=str(error))
        return 75
    after = model_fingerprint(model)
    if before != after or any(p.grad is not None for p in model.parameters()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Source parameters were not frozen')
    peak = torch.cuda.max_memory_allocated() / 1024**3
    del model
    gc.collect()
    torch.cuda.empty_cache()
    train = cached_features(out / 'train_features', ident, 'train', len(views['train']))
    dev = cached_features(out / 'dev_features', ident, 'dev', len(views['dev']))
    old = {r['row_id']: r for r in map(json.loads, (source / 'dev_predictions.jsonl').read_text().splitlines())}
    original = np.asarray([old[r['row_id']]['probabilities'] for r in views['dev']])
    difference = float(abs(original - dev['native_probs']).max())
    if difference > 1e-6 or not np.array_equal(original.argmax(1), dev['native_probs'].argmax(1)):
        raise ValueError(f'Original selected head does not reproduce: max difference {difference}')
    mean, scale = normalization(train['global'])
    labels = np.asarray([r['main_label'] for r in views['train']])
    results = {}
    for arm in ARMS:
        if (ROOT / c['output_dir'] / 'STOP_REQUESTED').exists():
            progress(phase='paused', reason='Requested before readout')
            return 75
        folder = out / arm
        folder.mkdir(exist_ok=True)
        if not (folder / 'result.json').exists():
            progress(phase='fit_head', arm=arm, phase_started_unix=time.time())
            started = time.monotonic()
            x, z = design(train, arm, mean, scale), design(dev, arm, mean, scale)
            head, probabilities, warnings = fit_head(x, labels, z, c['logistic'])
            elapsed = time.monotonic() - started
            if elapsed > c['max_head_seconds']:
                raise RuntimeError('Head fit exceeded predeclared time budget')
            save_npz(folder / 'model.npz', coefficients=head.coef_, intercept=head.intercept_, mean=mean, scale=scale)
            with (folder / 'dev_predictions.jsonl.tmp').open('w', encoding='utf-8') as stream:
                for row, probs in zip(views['dev'], probabilities):
                    stream.write(json.dumps({'row_id': row['row_id'], 'group_id': row['group_id'], 'gold': row['main_label'],
                                             'prediction': int(probs.argmax()), 'probabilities': probs.tolist()}) + '\n')
            os.replace(folder / 'dev_predictions.jsonl.tmp', folder / 'dev_predictions.jsonl')
            result = {'identity': ident, 'arm': arm, 'primary_dev': scores([r['main_label'] for r in views['dev']], probabilities.argmax(1), [0, 1, 2]),
                      'converged': not warnings, 'convergence_warnings': warnings, 'iterations': head.n_iter_.tolist(),
                      'parameters': int(head.coef_.size + head.intercept_.size), 'elapsed_seconds': elapsed,
                      'train_negative_log_likelihood': float(log_loss(labels, head.predict_proba(x), labels=[0, 1, 2])),
                      'model_sha256': sha256(folder / 'model.npz'), 'predictions_sha256': sha256(folder / 'dev_predictions.jsonl')}
            write_json(folder / 'result.json', result)
            del x, z, head
        results[arm] = validate_head(folder, dev, views['dev'], arm, ident, (mean, scale))
        progress(phase='head_complete', arm=arm, macro_f1=results[arm]['primary_dev']['macro_f1'])
    verify_hashes(lock['input_sha256'])
    result = {'identity': ident, 'source_frozen': before == after, 'source_state_before': before, 'source_state_after': after,
              'original_head_max_probability_difference': difference, 'peak_cuda_allocated_gib': peak,
              'heads': results, 'all_heads_converged': all(r['converged'] for r in results.values()),
              'test_loaded': False, 'full_encoder_finetuning_runs': 0}
    write_json(out / 'result.json', result)
    progress(phase='complete')
    print(json.dumps({'seed': seed, 'heads': {a: r['primary_dev']['macro_f1'] for a, r in results.items()}}), flush=True)


def validate_seed(c, lock, seed, smoke, recovery=False):
    out = ROOT / c['smoke_output_dir' if smoke else 'output_dir'] / (f'seed{seed}_recovery' if recovery else f'seed{seed}')
    r = read_json(out / 'result.json')
    ident = identity(c, lock, seed, smoke)
    if r['identity'] != ident or not r['source_frozen'] or r['source_state_before'] != r['source_state_after'] or r['test_loaded']:
        raise ValueError('Completed probe identity/freeze audit mismatch')
    views, _, _, _ = load_data(dict(lock['source_config'], train_limit=24 if smoke else 0, dev_limit=12 if smoke else 0))
    dev = cached_features(out / 'dev_features', ident, 'dev', len(views['dev']))
    train = cached_features(out / 'train_features', ident, 'train', len(views['train']))
    norm = normalization(train['global'])
    for arm in ARMS:
        if validate_head(out / arm, dev, views['dev'], arm, ident, norm) != r['heads'][arm]:
            raise ValueError('Readout summary differs')
    return r


def summary(c, dest, completed, smoke, recovery=False):
    arms = {a: {} for a in ARMS}
    for seed, r in completed.items():
        for arm in ARMS:
            s = r['heads'][arm]['primary_dev']
            arms[arm][str(seed)] = {'macro_f1': s['macro_f1'], 'accuracy': s['accuracy'],
                                    'offensive_recall': s['per_class'][1]['recall'], 'hate_recall': s['per_class'][2]['recall'],
                                    'clean_fpr': 1 - s['per_class'][0]['recall']}
    complete = len(completed) == (1 if smoke else 3) and (not smoke or recovery)
    contrasts = {name: compare_results(arms['evidence'], arms[name], c['model_seeds']) for name in ('uniform', 'shuffled')}
    decision = 'pending'
    if complete and not smoke:
        converged = all(r['all_heads_converged'] for r in completed.values())
        decision = ('inconclusive_optimizer' if not converged else 'screen_pass_design_next_protocol'
                    if all(v['decision'] == 'screen_pass' for v in contrasts.values()) else 'screen_not_met_close_branch')
    r = {'complete': complete, 'smoke_only': smoke, 'completed_source_seeds': len(completed),
         'completed_head_probes': len(completed) * 3, 'total_head_probes': 3 if smoke else 9,
         'full_encoder_finetuning_runs': 0, 'test_loaded': False, 'recovery_verified': recovery,
         'lock_sha256': sha256(ROOT / c['output_dir'] / 'suite_lock.json'),
         'summary': {a: aggregate(v) for a, v in arms.items()}, 'evidence_minus': contrasts,
         'decision': decision, 'updated_at': stamp()}
    write_json(dest / 'suite_summary.json', r)
    lines = ['# Frozen Evidence Probe', '', f"Validated readouts: {r['completed_head_probes']}/{r['total_head_probes']}.",
             'Frozen LS sources, dev-selected previously; exploratory feature screen.', '',
             '| Arm | Macro-F1 mean | Sample SD |', '|---|---:|---:|']
    for arm, v in r['summary'].items():
        if v:
            m = v['macro_f1']
            sd = f"{m['sample_sd']:.6f}" if m['sample_sd'] is not None else 'NA'
            lines.append(f"| {arm} | {m['mean']:.6f} | {sd} |")
    lines += ['', f'Decision: {decision}.', 'No automatic full fine-tuning follows this screen.',
              'Source models were selected on this dev set. This is not independent confirmation or an end-to-end candidate comparison.']
    (dest / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def queue(c, smoke):
    if other_workers():
        raise RuntimeError('Another journal worker is active')
    out = ROOT / c['output_dir']
    if (out / 'STOP_REQUESTED').exists():
        raise RuntimeError('Resume requires explicitly clearing the requested stop')
    lock = load_lock(c)
    dest = ROOT / c['smoke_output_dir' if smoke else 'output_dir']
    dest.mkdir(parents=True, exist_ok=True)
    if not smoke:
        small = read_json(ROOT / c['smoke_output_dir'] / 'suite_summary.json')
        if not small['complete'] or not small['recovery_verified'] or small['lock_sha256'] != sha256(out / 'suite_lock.json'):
            raise ValueError('Real-model smoke and exact feature recovery required')
    guard = out / 'active_queue.lock'
    if guard.exists():
        previous = read_json(guard)
        if psutil.pid_exists(previous['pid']):
            raise RuntimeError('Supervisor already active or PID reused')
        guard.unlink()
    with guard.open('x') as stream:
        json.dump({'pid': os.getpid()}, stream)
    ledger_path = out / 'budget_ledger.json'
    ledger = read_json(ledger_path) if ledger_path.exists() else {'charged_seconds': 0., 'attempts': [], 'active': None}
    if ledger['active']:
        ledger['charged_seconds'] += ledger['active']['seconds'] + 10
        ledger['attempts'].append(dict(ledger['active'], interrupted=True))
        ledger['active'] = None
    write_json(ledger_path, ledger)
    completed, child, awake = {}, None, False
    state = {'state': 'starting', 'pid': os.getpid(), 'completed_head_probes': 0, 'test_loaded': False, 'smoke_only': smoke}
    def update(**values):
        state.update(values, updated_at=stamp(), preventing_system_sleep=awake)
        write_json(dest / 'queue_state.json', state)
    def run(seed, recovery=False, first=False):
        nonlocal child
        if (out / 'STOP_REQUESTED').exists():
            raise Pause('User requested stop')
        if ledger['charged_seconds'] >= c['max_worker_seconds']:
            raise RuntimeError('Probe worker budget exhausted')
        folder = dest / (f'seed{seed}_recovery' if recovery else f'seed{seed}')
        folder.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, '-u', str(Path(__file__)), '--worker', '--seed', str(seed)]
        args += ['--smoke'] if smoke else []
        args += ['--recovery'] if recovery else []
        args += ['--stop-first-chunk'] if first else []
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                   HF_HUB_DISABLE_PROGRESS_BARS='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        started = time.monotonic()
        ledger['active'] = {'seed': seed, 'smoke': smoke, 'recovery': recovery, 'seconds': 0.}
        write_json(ledger_path, ledger)
        with (folder / 'console.log').open('a', encoding='utf-8') as stream:
            child = subprocess.Popen(args, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            update(state='running', seed=seed, child_pid=child.pid)
            stop_time = None
            while child.poll() is None:
                elapsed = time.monotonic() - started
                ledger['active']['seconds'] = elapsed
                write_json(ledger_path, ledger)
                update(worker_seconds=elapsed)
                if ledger['charged_seconds'] + elapsed >= c['max_worker_seconds']:
                    raise RuntimeError('Probe worker budget exhausted')
                progress_path = folder / 'progress.json'
                progress = read_json(progress_path) if progress_path.exists() else {}
                if progress.get('phase') == 'fit_head' and time.time() - progress['phase_started_unix'] > c['max_head_seconds'] + 5:
                    raise RuntimeError('Head optimizer time limit reached; no automatic retry')
                if (out / 'STOP_REQUESTED').exists():
                    stop_time = stop_time or time.monotonic()
                    if progress.get('phase') == 'fit_head' or time.monotonic() - stop_time > 90:
                        raise Pause('Stopping worker; retaining durable features and completed heads')
                time.sleep(2)
            code = child.returncode
            child = None
        elapsed = time.monotonic() - started
        ledger['attempts'].append(dict(ledger['active'], seconds=elapsed, returncode=code))
        ledger['charged_seconds'] += elapsed
        ledger['active'] = None
        write_json(ledger_path, ledger)
        if code == 75 and not first:
            raise Pause('Feature extraction stopped with a durable chunk')
        if code != (75 if first else 0):
            raise RuntimeError(f'Worker exited{code}; inspect {folder / "console.log"}')
    try:
        if os.name == 'nt':
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
            if not awake:
                raise RuntimeError('Sleep prevention failed')
        for seed in ([42] if smoke else c['model_seeds']):
            folder = dest / f'seed{seed}'
            if not (folder / 'result.json').exists():
                run(seed)
            completed[seed] = validate_seed(c, lock, seed, smoke)
            summary(c, dest, completed, smoke)
            update(completed_head_probes=len(completed) * 3, child_pid=None)
        if smoke:
            recovery_folder = dest / 'seed42_recovery'
            if not (recovery_folder / 'train_features/manifest.json').exists():
                run(42, recovery=True, first=True)
            if not (recovery_folder / 'result.json').exists():
                run(42, recovery=True)
            validate_seed(c, lock, 42, True, recovery=True)
            for split, count in (('train', 24), ('dev', 12)):
                a = cached_features(dest / f'seed42/{split}_features', identity(c, lock, 42, True), split, count)
                b = cached_features(recovery_folder / f'{split}_features', identity(c, lock, 42, True), split, count)
                if any(not np.array_equal(a[k], b[k]) for k in FEATURE_KEYS):
                    raise ValueError('Recovered features differ from uninterrupted extraction')
            for arm in ARMS:
                if sha256(dest / f'seed42/{arm}/dev_predictions.jsonl') != sha256(recovery_folder / arm / 'dev_predictions.jsonl'):
                    raise ValueError('Recovered readout predictions differ')
            write_json(dest / 'recovery_verification.json', {'passed': True, 'bitwise_features': True, 'identical_readout_predictions': True})
        summary(c, dest, completed, smoke, recovery=smoke)
        update(state='complete', child_pid=None, seed=None)
    except BaseException as error:
        if child is not None and child.poll() is None:
            stop_worker(child)
        if ledger['active']:
            ledger['charged_seconds'] += ledger['active']['seconds'] + 2
            ledger['attempts'].append(dict(ledger['active'], error=str(error)))
            ledger['active'] = None
            write_json(ledger_path, ledger)
        update(state='paused' if isinstance(error, Pause) else 'failed', child_pid=None, error=str(error))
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
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--seed', type=int, choices=[42, 2024, 3407])
    parser.add_argument('--recovery', action='store_true')
    parser.add_argument('--stop-first-chunk', action='store_true')
    args = parser.parse_args()
    c = root_config()
    if (args.recovery or args.stop_first_chunk) and not (args.worker and args.smoke and args.seed == 42):
        raise ValueError('Recovery flags are seed42 smoke-worker only')
    if args.worker:
        if args.seed is None or args.preflight:
            raise ValueError('Worker needs a declared seed')
        return worker(c, args.seed, args.smoke, args.recovery, args.stop_first_chunk)
    if args.seed is not None:
        raise ValueError('Supervisor seed selection is fixed')
    preflight(c) if args.preflight else queue(c, args.smoke)


if __name__ == '__main__':
    sys.exit(main())
