"""Reproduce the completed nine-run suite; CPU analysis, no new inference/test."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.boundary_contrast import MASTER, ARMS, load_data
from tools.analyze_aux_ablation import LABELS, SEEDS, align_predictions, describe, metrics, sign_flip_diagnostic, transitions
from tools.analyze_content_controls import case_comparison
from tools.analyze_linear_span import input_groups
from tools.analyze_vicorpreviews_native import calibration, cluster_bootstrap
from tools.audit_common import ROOT, read_csv, read_json, sha256, write_csv, write_json
from tools.prepare_content_controls import immutable_json
from tools.run_boundary_contrast import compare_metadata, load_lock, validate_run
from tools.run_native_span_weight import verify_hashes

OUT = ROOT / 'audits/boundary_contrast_analysis_v1'
CONTRASTS = (('r1', 'r0'), ('r2', 'r0'), ('r2', 'r1'))
LIMITATIONS = [
    'Post-hoc analysis of repeatedly inspected development data and dev-selected checkpoints.',
    'Intervals condition on three fixed seeds; no seed resampling, checkpoint-selection or multiplicity correction.',
    'The native labels remain unchanged; human semantic review and annotation definitions remain pending.',
    'This tests one LAHN-style adaptation, not exact upstream reproduction or all contrastive methods.',
    'Prediction changes do not establish a causal representation or annotation-error explanation.',
    'Historical persistent-error cohorts are exploratory, not independent validation.',
]


def boundary_counts(score):
    cm = np.asarray(score['confusion_matrix'])
    return {f'{LABELS[i]}->{LABELS[j]}': int(cm[i, j])
            for i in range(3) for j in range(3) if i != j} | {
        'clean_off_crossings': int(cm[0, 1] + cm[1, 0]),
        'harmful_to_clean': int(cm[1:, 0].sum()),
        'clean_to_harmful': int(cm[0, 1:].sum()),
        'predicted_offensive': int(cm[:, 1].sum()),
    }


def arm_summary(gold, predictions, runs):
    out = {}
    for arm in ARMS:
        scores = [metrics(gold, predictions[arm, s]) for s in SEEDS]
        counts = [boundary_counts(v) for v in scores]
        stacked = np.stack([predictions[arm, s] for s in SEEDS])
        out[arm] = {
            'macro_f1': describe([v['macro_f1'] for v in scores]),
            'accuracy': describe([v['accuracy'] for v in scores]),
            'by_seed': {str(s): scores[i]['macro_f1'] for i, s in enumerate(SEEDS)},
            'classes': {name: {k: describe([v[k][c] for v in scores]) for k in ('precision', 'recall', 'f1')}
                        for c, name in enumerate(LABELS)},
            'mean_confusion_matrix': np.mean([v['confusion_matrix'] for v in scores], axis=0).tolist(),
            'boundaries': {k: describe([v[k] for v in counts]) for k in counts[0]},
            'persistent_wrong_all_three': {name: int(((gold == c) & (stacked != gold).all(0)).sum())
                                           for c, name in enumerate(LABELS)},
            'best_epochs': {str(s): runs[arm, s]['result']['best_epoch'] for s in SEEDS},
            'epoch_curves': {str(s): [v['primary_dev']['macro_f1'] for v in runs[arm, s]['history']] for s in SEEDS},
            'epoch_mean_macro_f1': [statistics.mean(runs[arm, s]['history'][e]['primary_dev']['macro_f1'] for s in SEEDS) for e in range(5)],
            'elapsed_seconds': describe([runs[arm, s]['result']['elapsed_seconds'] for s in SEEDS]),
            'peak_cuda_allocated_gib': describe([runs[arm, s]['result']['peak_cuda_allocated_gib'] for s in SEEDS]),
            'resume_counts': {str(s): runs[arm, s]['result']['resume_count'] for s in SEEDS},
            'calibration': {k: describe([runs[arm, s]['calibration'][k] for s in SEEDS]) for k in runs[arm, 42]['calibration']},
        }
    return out


def paired_analysis(gold, groups, predictions, candidate, control, replicates=5000):
    delta = [metrics(gold, predictions[candidate, s])['macro_f1'] - metrics(gold, predictions[control, s])['macro_f1'] for s in SEEDS]
    adapted = {(old, s): predictions[new, s] for old, new in (('m0', control), ('ms', candidate)) for s in SEEDS}
    return {'by_seed': dict(zip(map(str, SEEDS), delta)), **describe(delta),
            'wins': sum(v > 0 for v in delta), 'sign_flip': sign_flip_diagnostic(delta),
            'conditional_cluster_bootstrap': cluster_bootstrap(gold, groups, adapted, replicates, 251026),
            'transitions': {str(s): transitions(gold, predictions[control, s], predictions[candidate, s]) for s in SEEDS},
            'stable_cases': case_comparison(gold, np.stack([predictions[control, s] for s in SEEDS]),
                                             np.stack([predictions[candidate, s] for s in SEEDS]))}


def evaluate_screen(summary, rules):
    base, hard = summary['r0'], summary['r2']
    gains = {a: hard['macro_f1']['mean'] - summary[a]['macro_f1']['mean'] for a in ('r0', 'r1')}
    wins = {a: sum(hard['by_seed'][str(s)] > summary[a]['by_seed'][str(s)] for s in SEEDS) for a in gains}
    reduction = 1 - hard['boundaries']['clean_off_crossings']['mean'] / base['boundaries']['clean_off_crossings']['mean'] if base['boundaries']['clean_off_crossings']['mean'] else 0.
    recalls = {k: hard['classes'][k]['recall']['mean'] - base['classes'][k]['recall']['mean'] for k in LABELS}
    checks = {f'macro_gain_vs_{a}': gains[a] >= rules['macro_gain_vs_both'] for a in gains}
    checks.update({f'paired_wins_vs_{a}': wins[a] >= rules['wins_vs_both'] for a in wins})
    checks.update(clean_off_reduction=reduction >= rules['clean_off_error_reduction_vs_r0'],
                  clean_fpr_guard=-recalls['CLEAN'] <= rules['max_clean_fpr_increase'],
                  offensive_recall_guard=recalls['OFFENSIVE'] >= -rules['max_off_hate_recall_drop'],
                  hate_recall_guard=recalls['HATE'] >= -rules['max_off_hate_recall_drop'])
    return {'passed': all(checks.values()), 'checks': checks, 'macro_gains': gains, 'paired_wins': wins,
            'clean_off_error_reduction': reduction, 'recall_deltas': recalls}


def load_verified():
    master = read_json(MASTER)
    lock = load_lock(master)
    directory = ROOT / master['output_dir']
    suite, state = [read_json(directory / f'{n}.json') for n in ('suite_summary', 'queue_state')]
    if (not suite['complete'] or suite['completed_runs'] != 9 or suite['smoke_only'] or suite['test_loaded']
            or state['state'] != 'complete' or state['completed_runs'] != 9 or state['test_loaded']
            or suite['lock_sha256'] != sha256(directory / 'suite_lock.json')):
        raise ValueError('Require a complete, locked nine-run development suite')
    hashes = dict(lock['input_sha256'])

    def track(path, expected=None):
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise ValueError(f'Artifact changed: {path}')
        hashes[str(path)] = actual

    for name in ('suite_lock.json', 'suite_summary.json', 'queue_state.json', 'budget_ledger.json'):
        track(directory / name)
    for name in ('suite_summary.json', 'recovery_verification.json'):
        track(ROOT / master['smoke_output_dir'] / name)
    smoke = read_json(ROOT / master['smoke_output_dir'] / 'suite_summary.json')
    if not smoke['complete'] or not smoke['recovery_verified'] or smoke['lock_sha256'] != suite['lock_sha256']:
        raise ValueError('Matching completed smoke/recovery gates required')
    views, _, datasets, alignment, _, _ = load_data(master)
    rows = views['dev']
    gold = np.asarray([r['main_label'] for r in rows])
    values = datasets['dev'].values
    groups = input_groups(rows, values['input_ids'].numpy(), values['attention_mask'].numpy())
    predictions, probabilities, runs = {}, {}, {}
    for seed in SEEDS:
        reference = None
        for arm in ARMS:
            folder = directory / arm / f'seed{seed}'
            meta, result = validate_run(folder, master, arm, seed, False, lock)
            if reference is not None:
                compare_metadata(reference, meta)
            reference = meta
            for name in ('metadata.json', 'result.json', 'history.json'):
                track(folder / name)
            hashes[str(folder / result['selected_model_file'])] = result['selected_model_sha256']
            hashes[str(folder / 'dev_predictions.jsonl')] = result['dev_predictions_sha256']
            entries = [json.loads(line) for line in (folder / 'dev_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
            lookup = {r['row_id']: r for r in entries}
            key = (arm, seed)
            predictions[key] = align_predictions(entries, rows)
            probabilities[key] = np.asarray([lookup[r['row_id']]['probabilities'] for r in rows])
            if not np.array_equal(probabilities[key].argmax(1), predictions[key]):
                raise ValueError('Saved probabilities/predictions differ')
            runs[key] = {'result': result, 'history': read_json(folder / 'history.json'),
                         'calibration': calibration(gold, probabilities[key])}
            print(f'Verified {arm}/seed{seed}', flush=True)
    for path in (Path(__file__), ROOT / 'tests/test_boundary_contrast_analysis.py',
                 ROOT / 'tools/analyze_linear_span.py', ROOT / 'tools/analyze_vicorpreviews_native.py',
                 ROOT / 'tools/analyze_content_controls.py', ROOT / 'tools/analyze_aux_ablation.py'):
        track(path)
    return master, suite, rows, gold, groups, predictions, probabilities, runs, hashes, alignment


def historical_cohort(rows, gold, predictions, hashes):
    path = ROOT / 'audits/persistent_errors_20261024/analysis.json'
    previous = read_json(path)
    hashes[str(path)] = sha256(path)
    historical = []
    for name, expected in previous['input_sha256'].items():
        p = Path(name)
        if p.name != 'dev_predictions.jsonl':
            continue
        if sha256(p) != expected:
            raise ValueError('Historical prediction changed')
        hashes[name] = expected
        records = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines()]
        lookup = {r['row_id']: r for r in records}
        if len(lookup) != len(records) or set(lookup) != {r['row_id'] for r in rows} or any(lookup[r['row_id']]['gold'] != r['main_label'] for r in rows):
            raise ValueError('Historical cohort identities/gold differ')
        historical.append([lookup[r['row_id']]['prediction'] for r in rows])
    if len(historical) != 21:
        raise ValueError('Require all21 historical native runs')
    persistent = (np.asarray(historical) != gold).all(0)
    if int(persistent.sum()) != sum(previous['persistent_wrong_by_class'].values()):
        raise ValueError('Historical129-case cohort does not reproduce')
    counts = {}
    for arm in ARMS:
        stack = np.stack([predictions[arm, s] for s in SEEDS])
        counts[arm] = {'by_class': {name: {
            'rows': int(((gold == c) & persistent).sum()),
            'correct_all_three': int(((gold == c) & persistent & (stack == gold).all(0)).sum()),
            'wrong_all_three': int(((gold == c) & persistent & (stack != gold).all(0)).sum()),
            'correct_at_least_once': int(((gold == c) & persistent & (stack == gold).any(0)).sum()),
        } for c, name in enumerate(LABELS)}}
    return {'rows': int(persistent.sum()), 'arms': counts, 'independent_confirmation': False}, persistent


def markdown(report):
    lines = ['# Boundary Contrastive Benchmark: Verified Results', '',
             'Completed25 October2026 at19:28 UTC+7. Native ViCorpReviews dev only.',
             'Nine runs, three paired seeds, five epochs each. No new training/inference or final-test access in this analysis.', '',
             '## Main Scores', '', '| Arm | Macro-F1 mean +/- sampleSD | Accuracy mean | Best epochs42/2024/3407 |',
             '|---|---:|---:|---|']
    for a, s in report['summary'].items():
        lines.append(f"| {a.upper()} | {s['macro_f1']['mean']:.6f} +/- {s['macro_f1']['sample_sd']:.6f} | {s['accuracy']['mean']:.6f} | {' / '.join(map(str, s['best_epochs'].values()))} |")
    lines += ['', 'R0: main objective only. R1: random-negative contrastive. R2: LAHN-style hard negatives.',
              'All numbers are averages of independently scored seeds, not metrics of an averaged confusion matrix.', '',
              '## Paired Evidence', '', '| Contrast | Mean Macro-F1 delta | Wins | Conditional clustered95% interval |', '|---|---:|---:|---|']
    for name, effect in report['paired'].items():
        lo, hi = effect['conditional_cluster_bootstrap']['mean_over_fixed_seeds']['macro_f1']
        lines.append(f"| {name} | {effect['mean']:+.6f} | {effect['wins']}/3 | [{lo:+.6f}, {hi:+.6f}] |")
    lines += ['', 'These are conditional development-set intervals, NOT independent confirmation or seed-generalization intervals.', '',
              '## Class Trade-offs', '', '| Arm | Class | Precision | Recall | F1 |', '|---|---|---:|---:|---:|']
    for arm, summary in report['summary'].items():
        for name, values in summary['classes'].items():
            lines.append(f"| {arm.upper()} | {name} | {values['precision']['mean']:.4f} | {values['recall']['mean']:.4f} | {values['f1']['mean']:.4f} |")
    lines += ['', 'R2 improves CLEAN recall and HATE F1 but loses OFFENSIVE recall/F1; aggregate Macro-F1 hides that trade-off.', '',
              '## Direction Of Errors', '', '| Error/count | R0 mean | R2 mean | R2 minus R0 |', '|---|---:|---:|---:|']
    for name, value in report['summary']['r0']['boundaries'].items():
        after = report['summary']['r2']['boundaries'][name]['mean']
        lines.append(f"| {name} | {value['mean']:.2f} | {after:.2f} | {after-value['mean']:+.2f} |")
    lines += ['', 'Counts are per-seed means, not unique-case counts. Lower CLEAN->OFFENSIVE is partly offset by higher OFFENSIVE->CLEAN.', '',
              '## Locked Screen', '', '| Gate | Passed |', '|---|---|']
    lines += [f"| {k} | {v} |" for k, v in report['screen']['checks'].items()]
    lines += ['', 'Decision: close this fixed recipe without promotion. No automatic temperature/weight/seed/epoch sweep.', '',
              '## Persistent Errors', '', 'Exploratory129-case cohort wrong in all21 earlier runs:', '',
              '| Arm | Class | Cohort rows | Correct all3 | Wrong all3 | Correct at least once |', '|---|---|---:|---:|---:|---:|']
    for a, entry in report['historical_persistent']['arms'].items():
        for c, v in entry['by_class'].items():
            lines.append(f"| {a.upper()} | {c} | {v['rows']} | {v['correct_all_three']} | {v['wrong_all_three']} | {v['correct_at_least_once']} |")
    lines += ['', '## Next Gate', '',
              'Preserve the simple classifier as a reference, not a finalized journal contribution.',
              'Complete the existing blinded human review and request native label/target/span annotation definitions.',
              'Require a mechanism-specific hypothesis, matched controls and a bounded protocol before any new training.',
              'Do not spend the remaining C budget merely because nine slots remain; no automatic second backbone/corpus/test.', '',
              '## Limitations', ''] + ['- ' + x for x in report['limitations']]
    return '\n'.join(lines) + '\n'


def main():
    master, suite, rows, gold, groups, predictions, probabilities, runs, hashes, alignment = load_verified()
    summary = arm_summary(gold, predictions, runs)
    for a in ARMS:
        if summary[a]['by_seed'] != suite['summary'][a]['by_seed'] or any(abs(summary[a]['macro_f1'][k] - suite['summary'][a][k]) > 1e-12 for k in ('mean', 'sample_sd')):
            raise ValueError('Saved suite mean/SD do not reproduce')
    screen = evaluate_screen(summary, master['screen'])
    if screen['passed'] != suite['screen']['passed'] or abs(screen['clean_off_error_reduction'] - suite['screen']['clean_off_error_reduction']) > 1e-12:
        raise ValueError('Screen does not reproduce')
    paired = {f'{a}-{b}': paired_analysis(gold, groups, predictions, a, b) for a, b in CONTRASTS}
    cohort, persistent = historical_cohort(rows, gold, predictions, hashes)
    human = {}
    for name in ('reviewer_a.csv', 'reviewer_b.csv'):
        path = ROOT / 'audits/persistent_errors_20261024' / name
        _, form = read_csv(path)
        fields = ('reviewer', 'proposed_label_or_uncertain', 'target_and_context_notes', 'evidence_text', 'ambiguity_notes')
        human[name] = {'rows': len(form), 'rows_with_any_human_field': sum(any(r[k].strip() for k in fields) for r in form)}
        hashes[str(path)] = sha256(path)
    report = {'analysis_type': 'completed_native_dev_suite_post_hoc', 'dev_rows': len(rows),
              'support': np.bincount(gold, minlength=3).tolist(), 'seeds': list(SEEDS), 'summary': summary,
              'paired': paired, 'screen': screen, 'historical_persistent': cohort, 'human_review': human,
              'alignment': alignment, 'all_nine_runs_reproduced': True,
              'test_loaded': False, 'new_training': False, 'new_model_inference': False,
              'decision': 'close_fixed_recipe_no_promotion', 'limitations': LIMITATIONS, 'input_sha256': hashes}
    verify_hashes(hashes)
    immutable_json(OUT / 'analysis.json', report)
    (OUT / 'REPORT.md').write_text(markdown(report), encoding='utf-8')
    cases = []
    for i, row in enumerate(rows):
        cases.append({'row_id': row['row_id'], 'group_id': groups[i], 'native_gold': int(gold[i]),
                      'historical_persistent': bool(persistent[i]),
                      **{f'{a}_{s}': int(predictions[a, s][i]) for a in ARMS for s in SEEDS},
                      **{f'{a}_{s}_confidence': float(probabilities[a, s][i].max()) for a in ARMS for s in SEEDS}})
    write_csv(OUT / 'dev_cases_no_raw_text.csv', cases, list(cases[0]))
    print(json.dumps({'output': str(OUT), 'verified_inputs': len(hashes), 'screen': screen,
                      'paired_macro': {k: v['conditional_cluster_bootstrap']['mean_over_fixed_seeds']['macro_f1'] for k, v in paired.items()}}, indent=2))


if __name__ == '__main__':
    main()
