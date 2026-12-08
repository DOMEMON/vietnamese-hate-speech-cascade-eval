"""Prediction agreement and one fixed, exploratory offline policy; no inference."""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.analyze_aux_ablation import LABELS, SEEDS, describe, metrics
from tools.analyze_content_controls import verify_score
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.run_native_baselines import validate_probabilities

OUT = ROOT / 'audits/linear_span_analysis_v1'


def presence_policy(probabilities, records):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(records), 3) or not np.isfinite(probabilities).all():
        raise ValueError('Unaligned/nonfinite classification probabilities')
    predicted = probabilities.argmax(1)
    changed = predicted.copy()
    for i, row in enumerate(records):
        if predicted[i] == 0 and row['predicted_raw_indices']:
            changed[i] = 1 + probabilities[i, 1:].argmax()
    return changed


def consistency(predicted, records):
    if len(predicted) != len(records):
        raise ValueError('Unaligned class/span predictions')
    counts, by_class, relation = Counter(), {name: Counter() for name in LABELS}, Counter()
    for label, row in zip(predicted, records):
        if row['predicted_raw_indices'] is None:
            counts['projection_unavailable'] += 1
            continue
        counts['projection_supported'] += 1
        has_span = bool(row['predicted_raw_indices'])
        pattern = 'clean_with_span' if label == 0 and has_span else 'harmful_without_span' if label != 0 and not has_span else 'agree'
        counts[pattern] += 1
        by_class[LABELS[row['native_main_gold']]][pattern] += 1
        if row['gold_available']:
            relation[f"{LABELS[row['native_main_gold']]}:span_{'present' if row['gold_raw_indices'] else 'empty'}"] += 1
    supported = counts['projection_supported']
    return {'rows': len(records), 'counts': dict(counts), 'by_native_gold': {k: dict(v) for k, v in by_class.items()},
            'prediction_disagreement_rate': (counts['clean_with_span'] + counts['harmful_without_span']) / supported if supported else None,
            'gold_relation_known_supported_only': dict(relation)}


def main():
    primary_path = OUT / 'analysis.json'
    primary = read_json(primary_path)
    if not primary['all_six_runs_reproduced'] or primary['test_loaded']:
        raise ValueError('Verified primary analysis required')
    hashes = {str(primary_path): sha256(primary_path), str(Path(__file__)): sha256(Path(__file__)),
              str(ROOT / 'tests/test_linear_span_consistency.py'): sha256(ROOT / 'tests/test_linear_span_consistency.py')}
    per_seed, policy_deltas, rates = {}, {}, []
    for seed in SEEDS:
        folder = ROOT / f'experiments/linear_span_v1/ls/mean_span_seed{seed}'
        paths = [folder / name for name in ('dev_predictions.jsonl', 'span_dev_predictions.jsonl', 'result.json')]
        for path in paths:
            actual = sha256(path)
            if actual != primary['input_sha256'][str(path)]:
                raise ValueError('Prediction artifact changed after primary analysis')
            hashes[str(path)] = actual
        entries, records = [[json.loads(line) for line in p.read_text(encoding='utf-8').splitlines()] for p in paths[:2]]
        validate_probabilities(entries)
        lookup = {r['row_id']: r for r in entries}
        if len(lookup) != len(records) or {r['row_id'] for r in records} != set(lookup):
            raise ValueError('Class/span row IDs differ')
        ordered = [lookup[r['row_id']] for r in records]
        gold = np.asarray([r['native_main_gold'] for r in records])
        if any(r['gold'] != y for r, y in zip(ordered, gold)):
            raise ValueError('Class/span gold labels differ')
        probs = np.asarray([r['probabilities'] for r in ordered])
        original = probs.argmax(1)
        before = metrics(gold, original)
        verify_score(before, read_json(paths[2])['primary_dev'])
        changed = presence_policy(probs, records)
        after = metrics(gold, changed)
        c = consistency(original, records)
        rates.append(c['prediction_disagreement_rate'])
        per_seed[str(seed)] = {'original_consistency': c,
                              'fixed_policy_changes': int((changed != original).sum()),
                              'original_macro_f1': before['macro_f1'], 'policy_macro_f1': after['macro_f1'],
                              'original_confusion': before['confusion_matrix'], 'policy_confusion': after['confusion_matrix'],
                              'policy_additional_clean_false_positives': int(sum(after['confusion_matrix'][0][1:]) - sum(before['confusion_matrix'][0][1:]))}
        policy_deltas[str(seed)] = after['macro_f1'] - before['macro_f1']
    for path, expected in hashes.items():
        if sha256(Path(path)) != expected:
            raise ValueError('Supplement input changed during analysis')
    report = {'test_loaded': False, 'new_training': False, 'new_model_inference': False,
              'per_seed': per_seed, 'prediction_disagreement_rate': describe(rates),
              'fixed_policy_macro_f1_delta': {**describe(list(policy_deltas.values())), 'by_seed': policy_deltas},
              'fixed_policy': 'One-way rule: a CLEAN prediction with nonempty projected predicted span becomes argmax of saved OFFENSIVE/HATE probabilities; otherwise preserve prediction. No threshold search; no gold input. Unavailable projection falls back to original.',
              'interpretation': 'Exploratory dev-only sanity check, not a selected model or an evaluation of learned soft evidence pooling. Prediction disagreement is an operational output property, not proof that either output is wrong or unfaithful.',
              'gold_relation_scope': 'Observed known, projection-supported native dev annotations only; unknown spans are not negative gold and no universal label-ontology implication is asserted.',
              'input_sha256': hashes}
    write_json(OUT / 'consistency_analysis.json', report)
    print(json.dumps({'agreement_diagnostic': report['prediction_disagreement_rate'],
                      'fixed_policy_macro_f1_delta': report['fixed_policy_macro_f1_delta'],
                      'per_seed': per_seed}, indent=2))


if __name__ == '__main__':
    main()
