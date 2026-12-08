"""Verified post-hoc baseline comparison on native dev; no model inference."""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vicorpreviews_data import read_native_views
from tools.audit_common import ROOT, read_json, sha256, write_csv, write_json
from tools.analyze_aux_ablation import align_predictions, metrics, describe, transitions, sign_flip_diagnostic
from tools.analyze_content_controls import verify_score
from tools.analyze_vicorpreviews_native import cluster_bootstrap, calibration
from tools.prepare_vicorpreviews_v1 import Groups
from tools.run_native_baselines import validate_probabilities
from tools.run_native_span_weight import verify_hashes

SEEDS = (42, 2024, 3407)
ARMS = ('phobert_linear', 'visobert_linear', 'm0', 'ms')
CONTRASTS = (('phobert_linear', 'm0'), ('ms', 'phobert_linear'), ('visobert_linear', 'phobert_linear'))
OUT = ROOT / 'audits/native_baselines_analysis_v1'


def main():
    suite_dir = ROOT / 'experiments/native_baselines_v1'
    suite = read_json(suite_dir / 'suite_summary.json')
    if not suite['complete'] or suite['completed_runs'] != 6 or suite['test_loaded']:
        raise ValueError('Complete six-run dev baseline suite required')
    lock = read_json(suite_dir / 'suite_lock.json')
    if sha256(suite_dir / 'suite_lock.json') != suite['lock_sha256']:
        raise ValueError('Suite lock mismatch')
    verify_hashes(lock['input_sha256'])
    hashes = dict(lock['input_sha256'])

    def track(path, expected=None):
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise ValueError(f'Changed artifact: {path}')
        hashes[str(path)] = actual
        return path

    for path in (suite_dir / 'suite_lock.json', suite_dir / 'suite_summary.json', Path(__file__),
                 ROOT / 'tools/analyze_vicorpreviews_native.py', ROOT / 'tools/analyze_aux_ablation.py',
                 ROOT / 'tools/analyze_content_controls.py', ROOT / 'tools/prepare_vicorpreviews_v1.py'):
        track(path)
    base = read_json(ROOT / 'experiments/vicorpreviews_native_v1/resolved_configs/m0.json')
    views, fingerprints, manifest = read_native_views(base)
    rows = views['dev']
    gold = np.array([r['main_label'] for r in rows])
    predictions, runs = {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = (suite_dir / arm / f'mean_linear_seed{seed}' if 'linear' in arm else
                      ROOT / f'experiments/vicorpreviews_native_v1/{arm}/multitask_seed{seed}')
            result, meta, history = [read_json(track(folder / name)) for name in ('result.json', 'metadata.json', 'history.json')]
            if (result['test_loaded'] or result['smoke_only'] or result['seed'] != seed
                    or meta['subset_fingerprints'] != fingerprints or meta['data_manifest_sha256'] != manifest
                    or result['updates_completed'] != 5 * meta['updates_per_epoch']):
                raise ValueError('Run identity/cohort/update mismatch')
            track(folder / 'best_model.pt', result['selected_model_sha256'])
            path = track(folder / 'dev_predictions.jsonl', result['dev_predictions_sha256'])
            entries = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            validate_probabilities(entries)
            values = align_predictions(entries, rows)
            score = metrics(gold, values)
            verify_score(score, result['primary_dev'])
            if [h['epoch'] for h in history] != [1, 2, 3, 4, 5]:
                raise ValueError('Incomplete history')
            if max(history, key=lambda h: h['primary_dev']['macro_f1'])['epoch'] != result['best_epoch']:
                raise ValueError('Selected epoch mismatch')
            by_id = {r['row_id']: r for r in entries}
            probabilities = [by_id[r['row_id']]['probabilities'] for r in rows]
            predictions[arm, seed] = values
            runs[arm, seed] = dict(score=score, history=history, best_epoch=result['best_epoch'],
                                   parameters=meta['parameters'], seconds=result['elapsed_seconds'],
                                   peak_gib=result['peak_cuda_allocated_gib'], calibration=calibration(gold, probabilities))
            print(f'Validated {arm}/{seed}', flush=True)

    # Keep any identical tokenized dev inputs together, including across tokenizer variants.
    components = Groups()
    for row in rows:
        components.find(row['group_id'])
    lengths = {}
    for arm in ARMS[:2]:
        config = read_json(suite_dir / 'resolved_configs' / f'{arm}.json')
        tokenizer = AutoTokenizer.from_pretrained(config['model_name'], revision=config['model_revision'], local_files_only=True, use_fast=False)
        lookup, sizes = {}, []
        for row in rows:
            text = row[config['text_field']]
            sizes.append(len(tokenizer.encode(text, truncation=False)))
            key = tuple(tokenizer.encode(text, max_length=256, truncation=True))
            components.union(row['group_id'], lookup.setdefault(key, row['group_id']))
        lengths[arm] = np.array(sizes)
    groups = [components.find(r['group_id']) for r in rows]
    summary = {}
    for arm in ARMS:
        stack = np.stack([predictions[arm, s] for s in SEEDS])
        scores = [runs[arm, s]['score'] for s in SEEDS]
        cm = np.array([s['confusion_matrix'] for s in scores])
        summary[arm] = {
            'macro_f1': describe([s['macro_f1'] for s in scores]),
            'accuracy': describe([s['accuracy'] for s in scores]),
            'classes': {name: {key: describe([s[key][label] for s in scores]) for key in ('precision', 'recall', 'f1')}
                        for label, name in enumerate(('CLEAN', 'OFFENSIVE', 'HATE'))},
            'mean_confusion': cm.mean(0).tolist(),
            'persistent_errors_by_class': [int(((gold == label) & (stack != gold).all(0)).sum()) for label in range(3)],
            'best_epochs': [runs[arm, s]['best_epoch'] for s in SEEDS],
            'epoch_macro_f1': {str(s): [h['primary_dev']['macro_f1'] for h in runs[arm, s]['history']] for s in SEEDS},
            'parameters': runs[arm, 42]['parameters'],
            'training_seconds': describe([runs[arm, s]['seconds'] for s in SEEDS]),
            'peak_allocated_gib': describe([runs[arm, s]['peak_gib'] for s in SEEDS])}
    contrasts = {}
    for candidate, reference in CONTRASTS:
        deltas = [runs[candidate, s]['score']['macro_f1'] - runs[reference, s]['score']['macro_f1'] for s in SEEDS]
        pair = {(a, s): predictions[candidate if a == 'ms' else reference, s] for a in ('m0', 'ms') for s in SEEDS}
        contrasts[f'{candidate}_minus_{reference}'] = {
            'deltas': dict(zip(map(str, SEEDS), deltas)), 'mean': statistics.mean(deltas),
            'positive_seeds': sum(d > 0 for d in deltas), 'sign_flip_diagnostic': sign_flip_diagnostic(deltas),
            'transitions': {str(s): transitions(gold, predictions[reference, s], predictions[candidate, s]) for s in SEEDS},
            'conditional_group_bootstrap': cluster_bootstrap(gold, groups, pair, 5000, 191026)}
    masks = {'neither_tokenizer_truncated': (lengths['phobert_linear'] <= 256) & (lengths['visobert_linear'] <= 256),
             'either_tokenizer_truncated': (lengths['phobert_linear'] > 256) | (lengths['visobert_linear'] > 256)}
    for lower, upper in ((0, 32), (32, 64), (64, 128), (128, 256), (256, 10**9)):
        masks[f'phobert_tokens_{lower+1}_to_{upper}'] = (lengths['phobert_linear'] > lower) & (lengths['phobert_linear'] <= upper)
    cohorts = {}
    for name, mask in masks.items():
        cohorts[name] = {'rows': int(mask.sum()), 'support': np.bincount(gold[mask], minlength=3).tolist(),
            'macro_f1': {arm: describe([metrics(gold[mask], predictions[arm, s][mask])['macro_f1'] for s in SEEDS]) for arm in ARMS} if mask.any() else None}
    review = {}
    fields = ('reviewer', 'proposed_label_or_uncertain', 'target_and_context_notes', 'evidence_text', 'ambiguity_notes')
    for name in ('reviewer_a.csv', 'reviewer_b.csv'):
        path = ROOT / 'audits/native_span_weight_analysis_v1' / name
        with path.open(encoding='utf-8-sig', newline='') as stream:
            panel = list(csv.DictReader(stream))
        review[name] = {'rows': len(panel), 'rows_with_any_human_field': sum(any(r.get(k, '').strip() for k in fields) for r in panel)}
    report = {'test_loaded': False, 'new_training': False, 'seeds': list(SEEDS), 'rows': len(rows),
              'summary': summary, 'contrasts': contrasts, 'cohorts': cohorts, 'human_review': review,
              'tokenizer_truncated_rows': {a: int((v > 256).sum()) for a, v in lengths.items()},
              'limitations': 'Post-hoc dev-selected checkpoints; bootstrap conditions on three fixed seeds and selected checkpoints; no selection/multiplicity correction or independent confirmation. Cohorts are descriptive, not causal.',
              'input_sha256': hashes}
    write_json(OUT / 'analysis.json', report)
    cases = [dict(row_id=r['row_id'], group_id=groups[i], gold=int(gold[i]),
                  **{f'{a}_{s}': int(predictions[a, s][i]) for a in ARMS for s in SEEDS}) for i, r in enumerate(rows)]
    write_csv(OUT / 'dev_case_predictions.csv', cases, list(cases[0]))
    lines = ['# Native Baseline Analysis', '', 'Twelve verified dev runs: six new baselines and six reused M0/MS references. No test inference.', '',
             '| Model | Macro-F1 +/- SD | OFF F1 | HATE F1 | Best epochs |', '|---|---:|---:|---:|---|']
    for arm, r in summary.items():
        v = r['macro_f1']
        lines.append(f"| {arm} | {v['mean']:.4f} +/- {v['sample_sd']:.4f} | {r['classes']['OFFENSIVE']['f1']['mean']:.4f} | {r['classes']['HATE']['f1']['mean']:.4f} | {r['best_epochs']} |")
    lines += ['', '| Paired contrast | Mean delta | Conditional clustered 95% interval | Positive seeds |', '|---|---:|---|---:|']
    for name, r in contrasts.items():
        ci = r['conditional_group_bootstrap']['mean_over_fixed_seeds']['macro_f1']
        lines.append(f"| {name} | {r['mean']:+.5f} | [{ci[0]:+.5f}, {ci[1]:+.5f}] | {r['positive_seeds']}/3 |")
    lines += ['', report['limitations'], '', '## Token Coverage', '', json.dumps(report['tokenizer_truncated_rows']),
              'Both-tokenizers-untruncated cohort: ' + json.dumps(cohorts['neither_tokenizer_truncated']), '',
              '## Decision', '', 'PhoBERT-linear is a strong reference. The current complex head has no established advantage here.',
              'MS has extra span supervision and cannot isolate its effect from head design against the simple baseline.',
              'Next: matched mean-linear-plus-span arms with span loss0 and0.1, same graph/initialization/data/budget; three seeds each.',
              'This is a diagnostic comparison, not a new evidence-guided architecture or a novelty claim.',
              'Human review: ' + json.dumps(review),
              'Read reviewer questions in the accompanying docs. Do not infer human error labels automatically.',
              'DRW starts at epoch4; epoch3 peaks do not establish DRW harm or an optimal training horizon.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(OUT), 'contrasts': {k: {'mean': v['mean'], 'ci': v['conditional_group_bootstrap']['mean_over_fixed_seeds']['macro_f1']} for k, v in contrasts.items()}, 'human_review': review}, indent=2))


if __name__ == '__main__':
    main()
