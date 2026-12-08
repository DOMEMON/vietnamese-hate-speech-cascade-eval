"""Verify nine frozen readouts and report two fixed contrasts, without inference."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json, sha256, write_csv, write_json
from tools.analyze_aux_ablation import SEEDS, align_predictions, describe, metrics, transitions
from tools.analyze_linear_span import paired_bootstrap
from tools.analyze_content_controls import verify_score
from tools.run_frozen_evidence_probe import ARMS, load_lock, root_config, validate_seed
from tools.run_native_span_weight import compare_results, verify_hashes

OUT = ROOT / 'audits/frozen_evidence_probe_analysis_v1'


def main():
    c = root_config()
    lock = load_lock(c)
    directory = ROOT / c['output_dir']
    suite = read_json(directory / 'suite_summary.json')
    if not suite['complete'] or suite['smoke_only'] or suite['test_loaded'] or suite['completed_head_probes'] != 9:
        raise ValueError('All nine completed dev readouts required')
    if read_json(directory / 'queue_state.json')['state'] != 'complete':
        raise ValueError('Wait for supervisor accounting to finish before analysis')
    hashes = dict(lock['input_sha256'])
    for p in (Path(__file__), directory / 'suite_lock.json', directory / 'queue_state.json',
              directory / 'suite_summary.json', directory / 'budget_ledger.json'):
        hashes[str(p)] = sha256(p)
    from src.linear_span import load_data
    views, _, _, _ = load_data(lock['source_config'])
    rows = views['dev']
    gold = np.asarray([r['main_label'] for r in rows])
    mapping_path = ROOT / 'audits/linear_span_analysis_v1/dev_cases_no_raw_text.csv'
    hashes[str(mapping_path)] = sha256(mapping_path)
    with mapping_path.open(encoding='utf-8-sig', newline='') as stream:
        mapping = {r['row_id']: r for r in csv.DictReader(stream)}
    if set(mapping) != {r['row_id'] for r in rows} or any(int(mapping[r['row_id']]['native_gold']) != r['main_label'] for r in rows):
        raise ValueError('Bootstrap clusters do not match native dev')
    groups = [mapping[r['row_id']]['group_id'] for r in rows]
    predictions, results, flat = {}, {}, {a: {} for a in ARMS}
    for seed in SEEDS:
        result = validate_seed(c, lock, seed, False)
        results[str(seed)] = {'source_frozen': result['source_frozen'],
                              'source_probability_difference': result['original_head_max_probability_difference'],
                              'all_heads_converged': result['all_heads_converged'],
                              'peak_cuda_allocated_gib': result['peak_cuda_allocated_gib']}
        parent = directory / f'seed{seed}'
        hashes[str(parent / 'result.json')] = sha256(parent / 'result.json')
        for arm in ARMS:
            folder = parent / arm
            for name in ('result.json', 'model.npz', 'dev_predictions.jsonl'):
                hashes[str(folder / name)] = sha256(folder / name)
            entries = [json.loads(line) for line in (folder / 'dev_predictions.jsonl').read_text().splitlines()]
            predicted = align_predictions(entries, rows)
            predictions[arm, seed] = predicted
            s = result['heads'][arm]['primary_dev']
            verify_score(metrics(gold, predicted), s)
            flat[arm][str(seed)] = {'macro_f1': s['macro_f1'], 'accuracy': s['accuracy'],
                                    'offensive_recall': s['per_class'][1]['recall'],
                                    'hate_recall': s['per_class'][2]['recall'], 'clean_fpr': 1-s['per_class'][0]['recall']}
            results[str(seed)][arm] = {'iterations': result['heads'][arm]['iterations'],
                                       'converged': result['heads'][arm]['converged'],
                                       'parameters': result['heads'][arm]['parameters'],
                                       'seconds': result['heads'][arm]['elapsed_seconds']}
    contrasts = {}
    for control in ('uniform', 'shuffled'):
        screen = compare_results(flat['evidence'], flat[control], SEEDS)
        if screen != suite['evidence_minus'][control]:
            raise ValueError('Screen summary does not reproduce')
        pair = {(a, s): predictions['evidence' if a == 'ls' else control, s]
                for a in ('l0', 'ls') for s in SEEDS}
        contrasts[control] = {'screen': screen, 'bootstrap': paired_bootstrap(gold, groups, pair, 5000, 241024),
                              'transitions': {str(s): transitions(gold, predictions[control, s], predictions['evidence', s]) for s in SEEDS}}
    # Reconstruct common historical errors; no new source models are evaluated.
    historic = read_json(ROOT / 'audits/persistent_errors_20261024/analysis.json')
    old = []
    for name, digest in historic['input_sha256'].items():
        if name.endswith('dev_predictions.jsonl'):
            p = Path(name)
            if sha256(p) != digest:
                raise ValueError('Historical predictions changed')
            hashes[name] = digest
            entries = [json.loads(line) for line in p.read_text().splitlines()]
            old.append(align_predictions(entries, rows))
    if len(old) != 21:
        raise ValueError('Expected21 unique historical prediction files')
    persistent = (np.stack(old) != gold).all(0)
    residual = {a: {'correct_all_three': int(((np.stack([predictions[a, s] for s in SEEDS]) == gold).all(0) & persistent).sum()),
                    'mean_accuracy_on_historical_persistent': float(np.mean([predictions[a, s][persistent] == gold[persistent] for s in SEEDS]))}
                for a in ARMS}
    report = {'complete': True, 'test_loaded': False, 'new_model_inference': False,
              'new_encoder_finetuning_runs': 0, 'head_probes': 9, 'source_seeds': list(SEEDS), 'dev_rows': len(rows),
              'decision': suite['decision'], 'summary': suite['summary'], 'contrasts': contrasts,
              'source_and_optimizer_audits': results, 'historical_persistent_rows': int(persistent.sum()),
              'readouts_on_historical_persistent': residual,
              'limitations': 'Frozen LS encoders previously selected on this dev set. Fixed-head feature screen, not end-to-end training or independent confirmation. Bootstrap conditions on three fixed sources; no selection/multiplicity correction. Failure closes this budgeted branch, not all possible evidence models.',
              'input_sha256': hashes}
    verify_hashes(hashes)
    write_json(OUT / 'analysis.json', report)
    table = [{'arm': a, 'source_seed': s, **flat[a][str(s)], **results[str(s)][a]} for a in ARMS for s in SEEDS]
    write_csv(OUT / 'readouts.csv', table, list(table[0]))
    cases = [{'row_id': r['row_id'], 'native_gold': r['main_label'],
              **{f'{a}_{s}': int(predictions[a, s][i]) for a in ARMS for s in SEEDS}}
             for i, r in enumerate(rows) if persistent[i]]
    write_csv(OUT / 'historical_persistent_readouts_no_text.csv', cases, list(cases[0]))
    lines = ['# Frozen Evidence Readout Analysis', '', report['limitations'], '',
             '| Arm | Macro-F1 mean +/- sample SD | OFF recall | HATE recall | CLEAN FPR |', '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        s = suite['summary'][arm]
        lines.append(f"| {arm} | {s['macro_f1']['mean']:.6f} +/- {s['macro_f1']['sample_sd']:.6f} | {s['offensive_recall']['mean']:.4f} | {s['hate_recall']['mean']:.4f} | {s['clean_fpr']['mean']:.4f} |")
    for control, r in contrasts.items():
        delta = r['screen']['metrics']['macro_f1']['mean']
        ci = r['bootstrap']['mean_over_fixed_seeds']['macro_f1']
        lines += ['', f"Evidence minus {control}: {delta:+.6f}, conditional95% interval[{ci[0]:+.6f},{ci[1]:+.6f}]; {r['screen']['decision']}."]
    lines += ['', f"Decision: {suite['decision']}. No automatic full fine-tuning.",
              'All nine models replayed from saved coefficients and train-only normalization; source freeze audits and convergence flags are in analysis.json.',
              f"Historical all21-wrong rows: {int(persistent.sum())}. New readout behavior: {json.dumps(residual)}.",
              'Changed head objective/regularization and representation size prohibit an isolated comparison against the original LS head.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['pdf.fonttype'] = 42
    fig, ax = plt.subplots(figsize=(7.5, 4.7), layout='constrained')
    for s, color in zip(SEEDS, ('#007c91', '#686868', '#bb5a16')):
        ax.plot(range(3), [flat[a][str(s)]['macro_f1'] for a in ARMS], 'o-', label=f'Source seed{s}', color=color)
    ax.set(xticks=range(3), xticklabels=['Uniform', 'Predicted evidence', 'Shuffled weights'],
           ylabel='Development Macro-F1', title='Frozen LS representations: matched linear readouts')
    ax.legend(frameon=False)
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'frozen_readouts.{extension}', dpi=180)
    plt.close(fig)
    print(json.dumps({'output': str(OUT), 'decision': suite['decision'],
                      'macro_f1': {a: v['macro_f1'] for a, v in suite['summary'].items()}}, indent=2))


if __name__ == '__main__':
    main()
