"""Reproduce six native-dev runs and analyze matched span supervision on CPU."""
from __future__ import annotations

import csv
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.linear_span import load_data
from tools.analyze_aux_ablation import LABELS, SEEDS, align_predictions, describe, metrics, sign_flip_diagnostic, transitions
from tools.analyze_content_controls import case_comparison
from tools.analyze_native_span_weight import transition
from tools.analyze_vicorpreviews_native import calibration, cluster_bootstrap, span_details
from tools.audit_common import ROOT, read_json, sha256, write_csv, write_json
from tools.evaluate_native_aux_dev import character_f1
from tools.prepare_vicorpreviews_v1 import Groups
from tools.run_linear_span import MASTER, compare_pair, load_lock, validate_run
from tools.run_native_span_weight import compare_results, flatten, verify_hashes

ARMS = ('l0', 'ls')
OUT = ROOT / 'audits/linear_span_analysis_v1'
LIMITATIONS = ('Post-hoc analysis of development-selected checkpoints on three fixed seeds. '
               'Cluster intervals do not resample training seeds or correct checkpoint selection, '
               'multiple comparisons, or repeated development-set use. Cohorts and span/classification '
               'associations are descriptive; no independent confirmation or causal explanation claim.')


def paired_bootstrap(gold, groups, predictions, replicates=5000, seed=201026):
    if set(predictions) != {(a, s) for a in ARMS for s in SEEDS}:
        raise ValueError('All six paired predictions required')
    adapted = {(old, s): predictions[new, s] for old, new in (('m0', 'l0'), ('ms', 'ls')) for s in SEEDS}
    return cluster_bootstrap(gold, groups, adapted, replicates, seed)


def input_groups(rows, token_ids, attention_mask):
    if len(rows) != len(token_ids) or np.shape(token_ids) != np.shape(attention_mask):
        raise ValueError('Token inputs must align with native dev rows')
    groups, seen = Groups(), {}
    for row, ids, mask in zip(rows, token_ids, attention_mask):
        key = tuple(int(i) for i, active in zip(ids, mask) if active)
        if not key:
            raise ValueError('Empty active input')
        groups.union(row['group_id'], seen.setdefault(key, row['group_id']))
    return [groups.find(r['group_id']) for r in rows]


def cohort_summary(gold, predictions, mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != np.shape(gold):
        raise ValueError('Cohort mask does not align')
    support = np.bincount(gold[mask], minlength=3)
    result = {'rows': int(mask.sum()), 'support': support.tolist(), 'arms': {}}
    if not mask.any():
        return result
    for arm in ARMS:
        scores = [metrics(gold[mask], predictions[arm, s][mask]) for s in SEEDS]
        result['arms'][arm] = {
            'accuracy': describe([v['accuracy'] for v in scores]),
            'macro_f1': describe([v['macro_f1'] for v in scores]) if (support > 0).all() else None,
            'recall': {name: describe([v['recall'][i] for v in scores]) if support[i] else None
                       for i, name in enumerate(LABELS)}}
    return result


def span_associations(gold, old, new, old_records, new_records):
    if not (len(gold) == len(old) == len(new) == len(old_records) == len(new_records)):
        raise ValueError('Unaligned span/classification observations')
    buckets = {name: [] for name in ('rescued', 'regressed', 'both_correct', 'both_wrong')}
    for y, p, q, a, b in zip(gold, old, new, old_records, new_records):
        if a['row_id'] != b['row_id'] or a['gold_raw_indices'] != b['gold_raw_indices']:
            raise ValueError('Paired span identity/gold mismatch')
        if not a['gold_available'] or not a['gold_raw_indices'] or a['predicted_raw_indices'] is None or b['predicted_raw_indices'] is None:
            continue
        before = character_f1(a['gold_raw_indices'], a['predicted_raw_indices'])
        after = character_f1(b['gold_raw_indices'], b['predicted_raw_indices'])
        buckets[transition(y, p, q)].append((before, after))
    return {name: {'rows': len(values),
                   'mean_l0_character_f1': statistics.mean(a for a, b in values) if values else None,
                   'mean_ls_character_f1': statistics.mean(b for a, b in values) if values else None,
                   'span_f1_improved': sum(b > a for a, b in values),
                   'span_f1_tied': sum(b == a for a, b in values),
                   'span_f1_worsened': sum(b < a for a, b in values)}
            for name, values in buckets.items()}


def load_verified():
    master = read_json(MASTER)
    configs, paths, lock = load_lock(master)
    directory = ROOT / master['output_dir']
    suite, state = [read_json(directory / f'{name}.json') for name in ('suite_summary', 'queue_state')]
    if (not suite['complete'] or suite['smoke_only'] or suite['test_loaded'] or suite['completed_runs'] != 6
            or state['state'] != 'complete' or state['test_loaded']
            or suite['lock_sha256'] != sha256(directory / 'suite_lock.json')):
        raise ValueError('Complete locked six-run development suite required')
    hashes = dict(lock['input_sha256'])

    def track(path, expected=None):
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise ValueError(f'Changed artifact: {path}')
        hashes[str(path)] = actual

    for path in (Path(__file__), ROOT / 'tests/test_linear_span_analysis.py', directory / 'suite_lock.json',
                 directory / 'suite_summary.json', directory / 'queue_state.json', directory / 'budget_ledger.json',
                 ROOT / master['smoke_output_dir'] / 'recovery_verification.json',
                 ROOT / 'tools/analyze_native_span_weight.py'):
        track(path)
    views, fingerprints, datasets, alignment = load_data(configs['l0'])
    rows = views['dev']
    gold = np.asarray([r['main_label'] for r in rows])
    tensor = datasets['dev'].values
    groups = input_groups(rows, tensor['input_ids'].numpy(), tensor['attention_mask'].numpy())
    token_lengths = tensor['attention_mask'].sum(1).numpy()
    predictions, probabilities, records, runs, flattened = {}, {}, {}, {}, {a: {} for a in ARMS}
    projection = None
    for seed in SEEDS:
        pair = {}
        for arm in ARMS:
            folder = directory / arm / f'mean_span_seed{seed}'
            meta, result = validate_run(folder, paths[arm], configs[arm], seed, False, lock)
            pair[arm] = meta
            for name in ('metadata.json', 'result.json', 'history.json'):
                track(folder / name)
            # validate_run already checked selected-model and prediction checksums.
            hashes[str(folder / 'best_model.pt')] = result['selected_model_sha256']
            hashes[str(folder / 'dev_predictions.jsonl')] = result['dev_predictions_sha256']
            hashes[str(folder / 'span_dev_predictions.jsonl')] = result['native_span_dev']['prediction_sha256']
            entries = [json.loads(line) for line in (folder / 'dev_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
            by_id = {v['row_id']: v for v in entries}
            key = (arm, seed)
            predictions[key] = align_predictions(entries, rows)
            probabilities[key] = np.asarray([by_id[r['row_id']]['probabilities'] for r in rows])
            records[key] = [json.loads(line) for line in (folder / 'span_dev_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
            current = [{k: v for k, v in r.items() if k not in ('predicted_active_subword_labels', 'predicted_raw_indices')} for r in records[key]]
            if projection is not None and current != projection:
                raise ValueError('Span gold/projection differs between runs')
            projection = current
            flattened[arm][str(seed)] = flatten(result, folder / 'span_dev_predictions.jsonl')
            runs[key] = {'score': metrics(gold, predictions[key]), 'result': result, 'metadata': meta,
                         'history': read_json(folder / 'history.json'), 'span_details': span_details(records[key]),
                         'calibration': calibration(gold, probabilities[key])}
            print(f'Verified {arm}/{seed}', flush=True)
        compare_pair(pair['l0'], pair['ls'])
    comparison = compare_results(flattened['ls'], flattened['l0'], SEEDS)
    if comparison != suite['paired_ls_minus_l0']:
        raise ValueError('Paired summary does not reproduce')
    for arm in ARMS:
        expected = suite['summary'][arm]['macro_f1']
        actual = {str(s): runs[arm, s]['score']['macro_f1'] for s in SEEDS}
        if actual != expected['by_seed'] or abs(statistics.mean(actual.values()) - expected['mean']) > 1e-12:
            raise ValueError('Arm summary does not reproduce')
    return rows, gold, groups, token_lengths, predictions, probabilities, records, runs, comparison, hashes, alignment


def analyze(rows, gold, groups, lengths, predictions, probabilities, records, runs, screen, alignment):
    summary = {}
    for arm in ARMS:
        scores = [runs[arm, s]['score'] for s in SEEDS]
        stack = np.stack([predictions[arm, s] for s in SEEDS])
        summary[arm] = {
            'macro_f1': describe([v['macro_f1'] for v in scores]),
            'by_seed': {str(s): runs[arm, s]['score']['macro_f1'] for s in SEEDS},
            'accuracy': describe([v['accuracy'] for v in scores]),
            'classes': {name: {field: describe([v[field][i] for v in scores]) for field in ('precision', 'recall', 'f1')}
                        for i, name in enumerate(LABELS)},
            'mean_confusion': np.mean([v['confusion_matrix'] for v in scores], axis=0).tolist(),
            'persistent_wrong': {name: int(((gold == i) & (stack != gold).all(0)).sum()) for i, name in enumerate(LABELS)},
            'best_epochs': {str(s): runs[arm, s]['result']['best_epoch'] for s in SEEDS},
            'epoch_curve': {str(s): [h['primary_dev']['macro_f1'] for h in runs[arm, s]['history']] for s in SEEDS},
            'parameters': runs[arm, 42]['metadata']['parameters'],
            'elapsed_seconds': describe([runs[arm, s]['result']['elapsed_seconds'] for s in SEEDS]),
            'peak_allocated_gib': describe([runs[arm, s]['result']['peak_cuda_allocated_gib'] for s in SEEDS]),
            'calibration': {k: describe([runs[arm, s]['calibration'][k] for s in SEEDS]) for k in runs[arm, 42]['calibration']},
            'span': {k: describe([runs[arm, s]['result']['native_span_dev'][k] for s in SEEDS]) for k in
                     ('positive_gold_mean_character_f1', 'empty_gold_false_positive_rate', 'positive_gold_any_prediction_recall')},
            'span_details': {k: describe([runs[arm, s]['span_details'][k] for s in SEEDS]) for k in
                             ('positive_only_mean_precision', 'positive_only_mean_recall', 'mean_predicted_to_gold_character_count_ratio')},
            'span_by_class': {name: {'positive_rows': runs[arm, 42]['span_details']['by_native_class'][name]['positive_supported_rows'],
                                    'character_f1': describe([runs[arm, s]['span_details']['by_native_class'][name]['character_f1'] for s in SEEDS])
                                    if runs[arm, 42]['span_details']['by_native_class'][name]['positive_supported_rows'] else None}
                              for name in LABELS}}
    reference = records['ls', 42]
    masks = {
        'positive_span_supported': [r['gold_available'] and bool(r['gold_raw_indices']) and r['predicted_raw_indices'] is not None for r in reference],
        'empty_span_supported': [r['gold_available'] and r['gold_raw_indices'] == [] and r['predicted_raw_indices'] is not None for r in reference],
        'unknown_span_gold': [not r['gold_available'] for r in reference],
        'projection_failure': [r['projection_issue'] is not None for r in reference],
        'truncated': [r['truncated'] for r in reference],
        'untruncated': [not r['truncated'] for r in reference],
        'has_placeholder': ['[PERSON]' in r['text'] or '[COMPANY]' in r['text'] for r in rows]}
    for low, high in ((0, 32), (32, 64), (64, 128), (128, 256)):
        masks[f'retained_tokens_{low+1}_to_{high}'] = (lengths > low) & (lengths <= high)
    deltas = {str(s): runs['ls', s]['score']['macro_f1'] - runs['l0', s]['score']['macro_f1'] for s in SEEDS}
    old, new = [np.stack([predictions[a, s] for s in SEEDS]) for a in ARMS]
    joint = {str(s): span_associations(gold, predictions['l0', s], predictions['ls', s], records['l0', s], records['ls', s]) for s in SEEDS}
    review = {}
    fields = ('reviewer', 'proposed_label_or_uncertain', 'target_and_context_notes', 'evidence_text', 'ambiguity_notes')
    for name in ('reviewer_a.csv', 'reviewer_b.csv'):
        with (ROOT / 'audits/native_span_weight_analysis_v1' / name).open(encoding='utf-8-sig', newline='') as stream:
            panel = list(csv.DictReader(stream))
        review[name] = {'rows': len(panel), 'rows_with_any_human_field': sum(any(r.get(k, '').strip() for k in fields) for r in panel)}
    return {
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'dev_rows': len(rows),
        'support': np.bincount(gold, minlength=3).tolist(), 'seeds': list(SEEDS),
        'test_loaded': False, 'new_training': False, 'new_model_inference': False, 'human_tags_inferred': False,
        'all_six_runs_reproduced': True, 'summary': summary, 'screen': screen,
        'paired_effect': {'by_seed': deltas, **describe(list(deltas.values())),
                          'leave_one_seed_out': {s: statistics.mean(v for k, v in deltas.items() if k != s) for s in deltas},
                          'sign_flip': sign_flip_diagnostic(list(deltas.values())),
                          'bootstrap': paired_bootstrap(gold, groups, predictions)},
        'transitions': {str(s): transitions(gold, predictions['l0', s], predictions['ls', s]) for s in SEEDS},
        'stable_cases': case_comparison(gold, old, new),
        'persistent_wrong_all_six': {name: int(((gold == i) & (old != gold).all(0) & (new != gold).all(0)).sum()) for i, name in enumerate(LABELS)},
        'matched_epoch_deltas': {str(e): describe([runs['ls', s]['history'][e-1]['primary_dev']['macro_f1'] - runs['l0', s]['history'][e-1]['primary_dev']['macro_f1'] for s in SEEDS]) for e in range(1, 6)},
        'span_classification_association_positive_only': joint,
        'cohorts_descriptive': {name: cohort_summary(gold, predictions, mask) for name, mask in masks.items()},
        'span_coverage': {k: runs['ls', 42]['result']['native_span_dev'][k] for k in
                          ('gold_known_rows', 'gold_unknown_rows', 'gold_known_projection_supported_rows', 'positive_gold_supported_rows',
                           'empty_gold_supported_rows', 'projection_failure_rows_all_dev')},
        'human_review': review, 'alignment': alignment, 'limitations': LIMITATIONS,
        'decision': 'close_this_auxiliary_loss_tuning_package_without_promotion',
        'next_gate': 'Human error review and nearest-method/control design before another candidate training protocol'}


def write_cases(rows, gold, groups, predictions, probabilities, records):
    cases = []
    for i, row in enumerate(rows):
        record = records['ls', 42][i]
        entry = {'row_id': row['row_id'], 'group_id': groups[i], 'native_gold': int(gold[i]),
                 'span_gold_available': record['gold_available'], 'truncated': record['truncated']}
        for seed in SEEDS:
            for arm in ARMS:
                span = records[arm, seed][i]
                entry[f'{arm}_{seed}'] = int(predictions[arm, seed][i])
                entry[f'{arm}_{seed}_confidence'] = float(probabilities[arm, seed][i].max())
                entry[f'{arm}_{seed}_positive_span_f1'] = character_f1(span['gold_raw_indices'], span['predicted_raw_indices']) if span['gold_available'] and span['gold_raw_indices'] and span['predicted_raw_indices'] is not None else None
            entry[f'transition_{seed}'] = transition(gold[i], predictions['l0', seed][i], predictions['ls', seed][i])
        entry['net_correct_seed_votes'] = int(sum(predictions['ls', s][i] == gold[i] for s in SEEDS)) - int(sum(predictions['l0', s][i] == gold[i] for s in SEEDS))
        cases.append(entry)
    write_csv(OUT / 'dev_cases_no_raw_text.csv', cases, list(cases[0]))


def write_plot(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['pdf.fonttype'] = 42
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), layout='constrained')
    colors = ('#007c91', '#686868', '#bb5a16')
    for seed, color in zip(SEEDS, colors):
        values = [report['summary'][a]['by_seed'][str(seed)] for a in ARMS]
        axes[0, 0].plot([0, 1], values, 'o-', color=color, label=f'Seed {seed}')
    axes[0, 0].set(xticks=[0, 1], xticklabels=['L0: span loss 0', 'LS: span loss 0.1'], ylabel='Dev Macro-F1', title='A. Three matched seed pairs')
    axes[0, 0].legend(frameon=False, fontsize=9)
    names = ('macro_f1', 'OFFENSIVE_recall', 'HATE_recall', 'benign_false_positive_rate')
    labels = ('Macro-F1', 'OFFENSIVE recall', 'HATE recall', 'CLEAN false-positive rate')
    intervals = report['paired_effect']['bootstrap']['mean_over_fixed_seeds']
    for i, (key, label) in enumerate(zip(names, labels)):
        mean_key = {'OFFENSIVE_recall': 'offensive_recall', 'HATE_recall': 'hate_recall', 'benign_false_positive_rate': 'clean_fpr'}.get(key, key)
        value = report['screen']['metrics'][mean_key]['mean'] * 100
        low, high = np.asarray(intervals[key]) * 100
        axes[0, 1].plot([low, high], [i, i], color='#007c91', linewidth=2)
        axes[0, 1].plot(value, i, 'o', color='#007c91')
    axes[0, 1].axvline(0, color='#777777', linewidth=1, linestyle='--')
    axes[0, 1].set(yticks=range(4), yticklabels=labels, xlabel='LS - L0 (percentage points)', title='B. Conditional clustered 95% intervals')
    axes[0, 1].invert_yaxis()
    delta = np.asarray(report['summary']['ls']['mean_confusion']) - report['summary']['l0']['mean_confusion']
    limit = max(1, abs(delta).max())
    im = axes[1, 0].imshow(delta, cmap='RdBu_r', vmin=-limit, vmax=limit)
    for i in range(3):
        for j in range(3):
            axes[1, 0].text(j, i, f'{delta[i,j]:+.1f}', ha='center', va='center', color='white' if abs(delta[i,j]) > .65 * limit else 'black')
    axes[1, 0].set(xticks=range(3), xticklabels=LABELS, yticks=range(3), yticklabels=LABELS,
                   xlabel='Predicted label', ylabel='Native gold label', title='C. Change in mean confusion counts')
    fig.colorbar(im, ax=axes[1, 0], fraction=.04)
    span = report['summary']['ls']
    values = [span['span_details']['positive_only_mean_precision']['mean'], span['span_details']['positive_only_mean_recall']['mean'],
              span['span']['positive_gold_mean_character_f1']['mean'], span['span']['empty_gold_false_positive_rate']['mean']]
    bars = axes[1, 1].bar(range(4), values, color=['#007c91', '#007c91', '#007c91', '#bb5a16'], width=.65)
    axes[1, 1].bar_label(bars, fmt='%.3f', padding=3)
    axes[1, 1].set(xticks=range(4), xticklabels=['Positive\nprecision', 'Positive\nrecall', 'Positive\nchar F1', 'Empty-gold\nfalse positives'],
                   ylim=(0, 1), title='D. Supervised LS span diagnostics')
    fig.suptitle('ViCorpReviews development: six verified runs, dev-selected checkpoints', fontsize=13)
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'linear_span_diagnostics.{extension}', dpi=180)
    plt.close(fig)


def write_report(report):
    r = report
    lines = ['# Matched Linear/Span Analysis', '',
             'All six native ViCorpReviews dev runs and selected prediction/weight hashes verified. No new inference or training.', '',
             '| Arm | Macro-F1 mean +/- sample SD | OFF recall | HATE recall | CLEAN FPR |', '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        s = r['summary'][arm]
        fpr = 1 - s['classes']['CLEAN']['recall']['mean']
        lines.append(f"| {arm} | {s['macro_f1']['mean']:.6f} +/- {s['macro_f1']['sample_sd']:.6f} | {s['classes']['OFFENSIVE']['recall']['mean']:.4f} | {s['classes']['HATE']['recall']['mean']:.4f} | {fpr:.4f} |")
    effect = r['paired_effect']
    ci = effect['bootstrap']['mean_over_fixed_seeds']['macro_f1']
    lines += ['', f"LS-minus-L0 mean Macro-F1: {effect['mean']:+.6f}; conditional clustered95% interval [{ci[0]:+.6f}, {ci[1]:+.6f}].",
              f"Seed deltas: {json.dumps(effect['by_seed'])}. Exploratory exact sign-flip p={effect['sign_flip']['p_two_sided']}.",
              f"Predeclared screen: {r['screen']['decision']}. {json.dumps(r['screen']['classification_screen'])}", '', r['limitations'], '',
              '## Classification Changes', '', '| Seed | Rescued | Regressed | Net correct examples |', '|---|---:|---:|---:|']
    for seed in SEEDS:
        values = r['transitions'][str(seed)].values()
        rescued = sum(v['rescued_exact_class'] for v in values)
        regressed = sum(v['regressed_exact_class'] for v in values)
        lines.append(f'| {seed} | {rescued} | {regressed} | {rescued-regressed:+d} |')
    lines += ['', 'Class-specific transitions, stable rescues/regressions, confidence and native cohorts are in analysis.json.',
              'dev_cases_no_raw_text.csv contains opaque row/group IDs and computed outcomes, not human semantic error tags.', '',
              '## Span And Classification', '',
              'L0 span head is unsupervised. Its span improvement to LS demonstrates learning the annotated auxiliary task; it is not an extraction benchmark or novelty claim.',
              'Positive-gold span precision/recall/F1 and empty-gold false positives use separate denominators. Unknown gold and projection failures remain explicit.',
              'Span/classification cross-tabs describe association. The main classifier does not take span logits as input; span quality does not establish faithful explanations.', '',
              '## Decision', '', 'Close this auxiliary-loss tuning package without promoting LS as the journal method.',
              'Keep L0/LS as strong matched references. Do not add loss weights, epochs or seeds automatically.',
              'Next gate: complete independent human error review and design nearest-method controls before any evidence-conditioned candidate protocol.',
              f"Human-review coverage: {json.dumps(r['human_review'])}.",
              '45 new full runs now complete since journal work began, plus six pilots. No final-test evaluation.', '',
              '## Figure', '', 'linear_span_diagnostics.png/pdf: selected-seed dev comparison and conditional intervals; aggregate diagnostics only.',
              'Panel B conditions on the same fixed seeds and selected checkpoints. Panel C counts are means over seeds. Panel D includes supported gold only.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    loaded = load_verified()
    rows, gold, groups, lengths, predictions, probabilities, records, runs, screen, hashes, alignment = loaded
    report = analyze(rows, gold, groups, lengths, predictions, probabilities, records, runs, screen, alignment)
    # Recheck the frozen inputs and selected artifacts after the analysis, before publishing outputs.
    verify_hashes(hashes)
    report['input_sha256'] = hashes
    write_json(OUT / 'analysis.json', report)
    write_cases(rows, gold, groups, predictions, probabilities, records)
    write_plot(report)
    write_report(report)
    print(json.dumps({'output': str(OUT), 'effect': report['paired_effect']['mean'],
                      'ci': report['paired_effect']['bootstrap']['mean_over_fixed_seeds']['macro_f1'],
                      'decision': report['decision']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
