"""Read-only, post-hoc error diagnosis; never train a classifier or load test data."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_csv, read_json, sha256, write_csv, write_json
from tools.prepare_persistent_error_review import FAMILIES

OUT = ROOT / 'audits/error_direction_20261024'
PANEL = ROOT / 'audits/persistent_errors_20261024'
LABELS = ('CLEAN', 'OFFENSIVE', 'HATE')
SEEDS = (42, 2024, 3407)


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def aligned_probabilities(records, rows):
    by_id = {r['row_id']: r for r in records}
    if len(by_id) != len(records) or set(by_id) != {r['row_id'] for r in rows}:
        raise ValueError('Prediction identities differ or are duplicated')
    ordered = [by_id[r['row_id']] for r in rows]
    if any(a['gold'] != b['main_label'] for a, b in zip(ordered, rows)):
        raise ValueError('Gold mismatch')
    p = np.asarray([r['probabilities'] for r in ordered], dtype=float)
    if (p.shape != (len(rows), 3) or not np.isfinite(p).all() or (p < 0).any()
            or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)):
        raise ValueError('Invalid probabilities')
    if not np.array_equal(p.argmax(1), [r['prediction'] for r in ordered]):
        raise ValueError('Prediction/probability mismatch')
    return p


def diagnostic(gold, p, persistent, row_ids):
    pred = p.argmax(1)
    wrong = pred != gold
    confidence = p.max(1)
    confusion = np.zeros((3, 3), dtype=int)
    np.add.at(confusion, (gold, pred), 1)
    ranks = (np.argsort(-p, axis=1, kind='stable') == gold[:, None]).argmax(1) + 1
    boundaries = {
        'clean_to_harmful': (gold == 0) & (pred != 0),
        'harmful_to_clean': (gold != 0) & (pred == 0),
        'offensive_to_hate': (gold == 1) & (pred == 2),
        'hate_to_offensive': (gold == 2) & (pred == 1),
    }
    if sum(int(v.sum()) for v in boundaries.values()) != int(wrong.sum()):
        raise ValueError('Error partition is not exhaustive')
    result = {'wrong_rows': int(wrong.sum()), 'confusion_matrix': confusion.tolist(),
              'clean_offensive_crossings': int(confusion[0, 1] + confusion[1, 0]),
              'error_boundaries': {k: int(v.sum()) for k, v in boundaries.items()},
              'persistent_boundaries': {k: int((v & persistent).sum()) for k, v in boundaries.items()},
              'persistent_mean_confidence': float(confidence[persistent].mean()) if persistent.any() else None,
              'persistent_gold_top2': int((persistent & (ranks <= 2)).sum()),
              'confidence_thresholds': {}, 'uncertainty_referral': {}}
    for threshold in (.8, .9, .95):
        result['confidence_thresholds'][str(threshold)] = {
            'wrong_high_confidence': int((wrong & (confidence >= threshold)).sum()),
            'persistent_high_confidence': int((persistent & (confidence >= threshold)).sum()),
        }
    # Fixed workloads, no threshold search and no label information in selection.
    for fraction in (.1, .2):
        order = sorted(range(len(gold)), key=lambda i: (confidence[i], row_ids[i]))
        referred = np.zeros(len(gold), dtype=bool)
        referred[order[:int(np.floor(len(gold) * fraction))]] = True
        result['uncertainty_referral'][str(fraction)] = {
            'referred_rows': int(referred.sum()),
            'errors_referred': int((referred & wrong).sum()),
            'persistent_referred': int((referred & persistent).sum()),
            'remaining_error_rate': float(wrong[~referred].mean()),
        }
    return result


def train_neighbors(train, queries):
    """Lexical audit only: vocabulary/IDF fit on train, no inference-time retrieval."""
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2,
                                 max_features=100000, sublinear_tf=True, dtype=np.float32)
    train_vectors = vectorizer.fit_transform([r['model_text'] for r in train])
    similarities = (vectorizer.transform([r['model_text'] for r in queries]) @ train_vectors.T).toarray()
    neighbors = []
    for query, scores in zip(queries, similarities):
        for label in range(3):
            eligible = [i for i, r in enumerate(train)
                        if r['main_label'] == label and r['group_id'] != query['group_id']]
            if not eligible:
                continue
            index = min(eligible, key=lambda i: (-float(scores[i]), train[i]['row_id']))
            neighbors.append({'case_id': query['case_id'], 'query_row_id': query['row_id'],
                              'neighbor_label': LABELS[label], 'train_row_id': train[index]['row_id'],
                              'cosine_similarity': float(scores[index]), 'train_text': train[index]['text']})
    return neighbors


def main():
    previous = read_json(PANEL / 'analysis.json')
    hashes = dict(previous['input_sha256'])
    for path, expected in hashes.items():
        if sha256(Path(path)) != expected:
            raise ValueError(f'Historical input changed: {path}')
    data = ROOT / 'data/processed/vicorpreviews_native_v1'
    rows = sorted(read_records(data / 'dev.jsonl'), key=lambda r: r['row_id'])
    train = sorted(read_records(data / 'train.jsonl'), key=lambda r: r['row_id'])
    gold = np.asarray([r['main_label'] for r in rows])
    ids = [r['row_id'] for r in rows]
    probabilities = {}
    for family, (directory, variant) in FAMILIES.items():
        for seed in SEEDS:
            path = ROOT / f'experiments/{directory}/{variant}_seed{seed}/dev_predictions.jsonl'
            if str(path) not in hashes:
                raise ValueError('Prediction not in historical audit')
            probabilities[f'{family}_{seed}'] = aligned_probabilities(read_records(path), rows)
    stack = np.stack([p.argmax(1) for p in probabilities.values()])
    persistent = (stack != gold).all(0)
    stable = persistent & (stack == stack[0]).all(0)
    if int(persistent.sum()) != sum(previous['persistent_wrong_by_class'].values()):
        raise ValueError('Persistent errors do not reproduce')
    key = read_json(PANEL / 'private_review_key.json')
    _, observations = read_csv(OUT / 'ai_panel_observations.csv')
    if len(observations) != 60 or {r['case_id'] for r in observations} != {r['case_id'] for r in key}:
        raise ValueError('AI notes must match the existing panel exactly')
    keys = {r['case_id']: r for r in key}
    tag_counts = {k: Counter() for k in ('persistent_error', 'correct_control')}
    joined = []
    for observation in observations:
        if observation['assessment_status'] != 'ai_provisional_not_gold':
            raise ValueError('AI notes must not be represented as human labels')
        k = keys[observation['case_id']]
        tag_counts[k['sampling_stratum']].update(set(observation['tags'].split('|')))
        joined.append(observation | {'native_gold': LABELS[k['native_gold']],
                                    'sampling_stratum': k['sampling_stratum'],
                                    'ls_predictions': '|'.join(LABELS[k['predictions'][f'ls_{s}']] for s in SEEDS)})
    case_path = ROOT / 'audits/linear_span_analysis_v1/dev_cases_no_raw_text.csv'
    _, case_rows = read_csv(case_path)
    case_by_id = {r['row_id']: r for r in case_rows}
    if set(case_by_id) != set(ids):
        raise ValueError('Historical truncation metadata identities differ')
    truncated = np.asarray([case_by_id[i]['truncated'] == 'True' for i in ids])
    available = np.asarray([case_by_id[i]['span_gold_available'] == 'True' for i in ids])
    summaries = {name: diagnostic(gold, p, persistent, ids) for name, p in probabilities.items()}
    all_three_high = persistent & np.logical_and.reduce([
        probabilities[f'ls_{s}'].max(1) >= .9 for s in SEEDS])
    transitions = Counter(f'{LABELS[y]}->{LABELS[p]}' for y, p in zip(gold[stable], stack[0, stable]))
    private_queries = [dict(next(r for r in rows if r['row_id'] == k['row_id']), case_id=k['case_id']) for k in key]
    neighbors = train_neighbors(train, private_queries)
    human_fields = ['reviewer', 'proposed_label_or_uncertain', 'target_and_context_notes', 'evidence_text', 'ambiguity_notes']
    human_progress = {}
    for name in ('reviewer_a.csv', 'reviewer_b.csv'):
        _, form = read_csv(PANEL / name)
        human_progress[name] = sum(any(r[field].strip() for field in human_fields) for r in form)
    for path in (Path(__file__), ROOT / 'tests/test_error_direction.py', OUT / 'ai_panel_observations.csv',
                 PANEL / 'analysis.json', PANEL / 'private_review_key.json', PANEL / 'reviewer_a.csv',
                 PANEL / 'reviewer_b.csv', ROOT / 'tools/audit_common.py'):
        hashes[str(path)] = sha256(path)
    result = {'analysis_type': 'post_hoc_exploratory_dev_diagnosis', 'test_loaded': False,
              'classifier_training': False, 'dataset_modified': False,
              'human_review_filled_rows': human_progress, 'human_validated_ai_tags': False,
              'cohort': {'train_rows': len(train), 'dev_rows': len(rows), 'historical_runs': len(stack)},
              'persistent': {'rows': int(persistent.sum()), 'stable_wrong_rows': int(stable.sum()),
                             'stable_wrong_transitions': dict(transitions),
                             'truncated_rows': int((persistent & truncated).sum()),
                             'span_gold_unavailable_rows': int((persistent & ~available).sum()),
                             'all_three_ls_wrong_confidence_ge_09_rows': int(all_three_high.sum())},
              'ls': {str(s): summaries[f'ls_{s}'] for s in SEEDS},
              'all_runs': summaries, 'ai_panel_tags_nonexclusive': {k: dict(v) for k, v in tag_counts.items()},
              'retrieval': {'purpose': 'private diagnostic only; no training pairs or new labels',
                            'idf_fit_split': 'train_only', 'query_split': 'dev_panel',
                            'neighbors': len(neighbors), 'similarity_is_not_semantic_equivalence': True},
              'limitations': ['Repeatedly inspected development data; not independent confirmation.',
                              'AI tags are provisional observations, not human evidence or native gold.',
                              'Panel is purposive and class-stratified; counts are not corpus prevalence.',
                              'Confidence is not correctness; referral is diagnostic, not calibrated deployment.',
                              'Same wrong label or lexical similarity does not establish annotation error.',
                              'No inference that a high score alone indicates overfitting.'],
              'input_sha256': hashes}
    for path, expected in hashes.items():
        if sha256(Path(path)) != expected:
            raise ValueError(f'Input changed during analysis: {path}')
    write_json(OUT / 'analysis.json', result)
    write_csv(OUT / 'ai_panel_joined_private.csv', joined, list(joined[0]))
    write_csv(OUT / 'private_train_neighbors.csv', neighbors, list(neighbors[0]))
    print(json.dumps({k: result[k] for k in ('persistent', 'ls', 'ai_panel_tags_nonexclusive', 'human_review_filled_rows')}, indent=2))


if __name__ == '__main__':
    main()
