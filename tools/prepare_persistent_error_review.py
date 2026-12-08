"""Verify 21 historical dev runs and prepare a separate blinded 60-case panel."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vicorpreviews_data import read_native_views
from tools.audit_common import ROOT, read_json, sha256, write_csv
from tools.prepare_content_controls import immutable_json

OUT = ROOT / 'audits/persistent_errors_20261024'
FAMILIES = {'m0': ('vicorpreviews_native_v1/m0', 'multitask'), 'ms10': ('vicorpreviews_native_v1/ms', 'multitask'),
            'ms1': ('native_span_weight_v1/ms_w1', 'multitask'),
            'phobert_linear': ('native_baselines_v1/phobert_linear', 'mean_linear'),
            'visobert_linear': ('native_baselines_v1/visobert_linear', 'mean_linear'),
            'l0': ('linear_span_v1/l0', 'mean_span'), 'ls': ('linear_span_v1/ls', 'mean_span')}
FIELDS = ['case_id', 'text', 'reviewer', 'proposed_label_or_uncertain', 'target_and_context_notes', 'evidence_text', 'ambiguity_notes']


def panel(rows, wrong, correct):
    chosen, groups = [], set()
    for kind, mask, quotas in (('persistent_error', wrong, (14, 13, 13)), ('correct_control', correct, (7, 7, 6))):
        for label, quota in enumerate(quotas):
            candidates = [i for i, r in enumerate(rows) if mask[i] and r['main_label'] == label]
            candidates.sort(key=lambda i: hashlib.sha256(f'241024:{kind}:{rows[i]["row_id"]}'.encode()).hexdigest())
            count = 0
            for i in candidates:
                if rows[i]['group_id'] in groups:
                    continue
                chosen.append((i, kind))
                groups.add(rows[i]['group_id'])
                count += 1
                if count == quota:
                    break
            if count != quota:
                raise ValueError('Insufficient unique review groups for fixed quotas')
    return sorted(chosen, key=lambda v: hashlib.sha256(('blind-order:' + rows[v[0]]['row_id']).encode()).hexdigest())


def preserve_form(path, rows):
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as stream:
            old = list(csv.DictReader(stream))
        if [(r['case_id'], r['text']) for r in old] != [(r['case_id'], r['text']) for r in rows]:
            raise ValueError('Existing human form has different cases; use a new panel version')
    else:
        write_csv(path, rows, FIELDS)


def main():
    known, hashes = {}, {}
    for name in ('vicorpreviews_native_analysis_v1', 'native_span_weight_analysis_v1', 'native_baselines_analysis_v1', 'linear_span_analysis_v1'):
        path = ROOT / 'audits' / name / 'analysis.json'
        report = read_json(path)
        hashes[str(path)] = sha256(path)
        for k, v in report.get('input_sha256', report.get('provenance', {}).get('input_sha256', {})).items():
            known[str((ROOT / Path(k)).resolve())] = v
    config_path = ROOT / 'experiments/vicorpreviews_native_v1/resolved_configs/m0.json'
    views, fp, manifest = read_native_views(read_json(config_path))
    cases_path = ROOT / 'audits/linear_span_analysis_v1/dev_cases_no_raw_text.csv'
    with cases_path.open(encoding='utf-8-sig', newline='') as stream:
        cases = {r['row_id']: r for r in csv.DictReader(stream)}
    rows = sorted(views['dev'], key=lambda r: r['row_id'])
    if set(cases) != {r['row_id'] for r in rows} or any(int(cases[r['row_id']]['native_gold']) != r['main_label'] for r in rows):
        raise ValueError('Prior cluster mapping differs from native dev')
    rows = [dict(r, group_id=cases[r['row_id']]['group_id']) for r in rows]
    gold = np.asarray([r['main_label'] for r in rows])
    predictions = {}
    for family, (directory, variant) in FAMILIES.items():
        for seed in (42, 2024, 3407):
            p = ROOT / f'experiments/{directory}/{variant}_seed{seed}/dev_predictions.jsonl'
            actual = sha256(p)
            if known.get(str(p.resolve())) != actual:
                raise ValueError(f'Unverified historical predictions: {p}')
            hashes[str(p)] = actual
            records = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines()]
            lookup = {r['row_id']: r for r in records}
            if len(records) != len(rows) or set(lookup) != set(cases) or any(lookup[r['row_id']]['gold'] != r['main_label'] for r in rows):
                raise ValueError('Historical row/gold mismatch')
            predictions[f'{family}_{seed}'] = np.asarray([lookup[r['row_id']]['prediction'] for r in rows])
    stack = np.stack(list(predictions.values()))
    wrong, correct = (stack != gold).all(0), (stack == gold).all(0)
    same_wrong = wrong & (stack == stack[0]).all(0)
    selected = panel(rows, wrong, correct)
    review, key = [], []
    for i, kind in selected:
        r = rows[i]
        case_id = 'PER-' + hashlib.sha256(('241024:' + r['row_id']).encode()).hexdigest()[:12]
        review.append(dict.fromkeys(FIELDS, '') | {'case_id': case_id, 'text': r['text']})
        key.append({'case_id': case_id, 'row_id': r['row_id'], 'group_id': r['group_id'], 'native_gold': r['main_label'],
                    'sampling_stratum': kind, 'predictions': {k: int(v[i]) for k, v in predictions.items()}})
    for path in (Path(__file__), config_path, cases_path, ROOT / 'data/processed/vicorpreviews_native_v1/manifest.json',
                 ROOT / 'data/processed/vicorpreviews_native_v1/train.jsonl', ROOT / 'data/processed/vicorpreviews_native_v1/dev.jsonl'):
        hashes[str(path)] = sha256(path)
    for path, expected in hashes.items():
        if sha256(Path(path)) != expected:
            raise ValueError('Review source changed during preparation')
    result = {'test_loaded': False, 'new_training': False, 'historical_runs': 21, 'dev_rows': len(rows),
              'persistent_wrong_by_class': {n: int((wrong & (gold == i)).sum()) for i, n in enumerate(('CLEAN', 'OFFENSIVE', 'HATE'))},
              'same_wrong_label_rows': int(same_wrong.sum()), 'panel_rows': len(review),
              'panel_sampling': '40 persistent errors (14/13/13) plus20 all-correct controls (7/7/6), hash241024, unique connected input groups',
              'fingerprints': fp, 'native_manifest_sha256': manifest, 'human_semantic_tags_generated': False, 'input_sha256': hashes}
    immutable_json(OUT / 'analysis.json', result)
    immutable_json(OUT / 'private_review_key.json', key)
    preserve_form(OUT / 'reviewer_a.csv', review)
    preserve_form(OUT / 'reviewer_b.csv', review)
    print(json.dumps({'persistent': result['persistent_wrong_by_class'], 'panel_rows': len(review), 'output': str(OUT)}))


if __name__ == '__main__':
    main()
