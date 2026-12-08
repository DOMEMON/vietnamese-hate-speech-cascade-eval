"""Verified six-run native DEV analysis with paired component-cluster bootstrap."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vicorpreviews_data import read_native_views
from src.vicorpreviews_metrics import native_span_summary
from tools.analyze_aux_ablation import LABELS, SEEDS, align_predictions, describe, metrics, sign_flip_diagnostic, transitions
from tools.analyze_content_controls import case_comparison, verify_score
from tools.audit_common import ROOT, read_json, sha256, write_csv, write_json
from tools.evaluate_native_aux_dev import character_f1, counts_prf, project_prediction, set_counts
from tools.run_vicorpreviews_native import compare_pair_metadata, validate_run

ARMS = ("m0", "ms")
DESTINATION = ROOT / "audits/vicorpreviews_native_analysis_v1"
METRIC_NAMES = ("macro_f1", "accuracy", *[f"{label}_precision" for label in LABELS],
                *[f"{label}_recall" for label in LABELS], *[f"{label}_f1" for label in LABELS],
                "benign_false_positive_rate", "harmful_to_clean_rate")


def score_matrices(matrices):
    cm = np.asarray(matrices)
    if cm.shape[-2:] != (3, 3) or (cm < 0).any():
        raise ValueError("Expected nonnegative three-class confusion matrices")
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support, predicted = cm.sum(-1), cm.sum(-2)
    divide = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    precision, recall = divide(tp, predicted), divide(tp, support)
    f1 = divide(2 * tp, support + predicted)
    return np.concatenate([f1.mean(-1)[..., None], divide(tp.sum(-1), support.sum(-1))[..., None],
                           precision, recall, f1,
                           divide(cm[..., 0, 1:].sum(-1), support[..., 0])[..., None],
                           divide(cm[..., 1:, 0].sum(-1), support[..., 1:].sum(-1))[..., None]], axis=-1)


def group_design(gold, groups):
    gold = np.asarray(gold)
    if gold.ndim != 1 or not len(gold) or len(groups) != len(gold) or not np.isin(gold, [0, 1, 2]).all():
        raise ValueError("Invalid paired cluster inputs")
    if set(gold) != {0, 1, 2}:
        raise ValueError("All three native classes required")
    names = sorted(set(groups))
    lookup = {name: i for i, name in enumerate(names)}
    inverse = np.asarray([lookup[name] for name in groups])
    members = [np.flatnonzero(inverse == i) for i in range(len(names))]
    strata = defaultdict(list)
    for i, indices in enumerate(members):
        strata[tuple(sorted(set(gold[indices].tolist())))].append(i)
    strata = [np.asarray(v) for _, v in sorted(strata.items())]
    return inverse, members, strata


def draw_group_weights(strata, group_count, rng):
    draws = np.concatenate([rng.choice(indices, size=len(indices), replace=True) for indices in strata])
    return np.bincount(draws, minlength=group_count)


def cluster_bootstrap(gold, groups, predictions, replicates, seed):
    if replicates < 100 or set(predictions) != {(a, s) for a in ARMS for s in SEEDS}:
        raise ValueError("Require >=100 replicates and all six predictions")
    inverse, members, strata = group_design(gold, groups)
    cells = np.zeros((2, 3, len(members), 9), dtype=np.int64)
    for ai, arm in enumerate(ARMS):
        for si, training_seed in enumerate(SEEDS):
            values = predictions[arm, training_seed]
            metrics(gold, values)
            np.add.at(cells[ai, si], (inverse, 3 * gold + values), 1)
    rng = np.random.default_rng(seed)
    deltas = np.empty((replicates, 3, len(METRIC_NAMES)))
    row_counts = []
    sizes = np.asarray([len(m) for m in members])
    for replicate in range(replicates):
        weights = draw_group_weights(strata, len(members), rng)
        cm = np.einsum("asgk,g->ask", cells, weights).reshape(2, 3, 3, 3)
        scores = score_matrices(cm)
        deltas[replicate] = scores[1] - scores[0]
        row_counts.append(int(weights @ sizes))
    return {"replicates": replicates, "sampling_seed": seed, "groups": len(members),
            "group_size_counts": dict(Counter(len(m) for m in members)),
            "resampled_rows_min_max": [min(row_counts), max(row_counts)],
            "stratification": "Group gold-label signature; each connected component resampled intact",
            "unit": "Native dev near/equal-input component, paired across all arms/seeds",
            "mean_over_fixed_seeds": {name: np.quantile(deltas.mean(1)[:, i], [0.025, 0.975]).tolist()
                                      for i, name in enumerate(METRIC_NAMES)},
            "macro_f1_by_seed": {str(s): np.quantile(deltas[:, i, 0], [0.025, 0.975]).tolist() for i, s in enumerate(SEEDS)},
            "checkpoint_selection_corrected": False, "multiple_comparisons_adjusted": False,
            "training_seeds_resampled": False, "independent_confirmation": False}


def calibration(gold, probabilities, bins=10):
    p = np.asarray(probabilities, dtype=float)
    if (p.shape != (len(gold), 3) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(1), 1.0, atol=1e-6, rtol=0)):
        raise ValueError("Invalid saved probabilities")
    confidence, predicted = p.max(1), p.argmax(1)
    correct = predicted == gold
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    ece = sum(np.mean(index == i) * abs(confidence[index == i].mean() - correct[index == i].mean())
              for i in range(bins) if (index == i).any())
    return {"negative_log_likelihood": float(-np.log(np.clip(p[np.arange(len(gold)), gold], 1e-12, 1)).mean()),
            "multiclass_brier": float(((p - np.eye(3)[gold]) ** 2).sum(1).mean()),
            "ece_equal_width_10_bins": float(ece),
            "mean_confidence_on_wrong": float(confidence[~correct].mean()) if (~correct).any() else None}


def span_details(records):
    supported = [r for r in records if r["gold_available"] and r["predicted_raw_indices"] is not None]
    positive = [r for r in supported if r["gold_raw_indices"]]
    empty = [r for r in supported if not r["gold_raw_indices"]]
    totals = Counter(tp=0, fp=0, fn=0)
    prs, recalls, ratios, ceilings = [], [], [], []
    for row in positive:
        counts = set_counts(row["gold_raw_indices"], row["predicted_raw_indices"])
        totals.update(counts)
        score = counts_prf(counts)
        prs.append(score["precision"])
        recalls.append(score["recall"])
        ratios.append(len(row["predicted_raw_indices"]) / len(row["gold_raw_indices"]))
        ceilings.append(character_f1(row["gold_raw_indices"], set(row["gold_raw_indices"]) & set(row["retained_raw_indices"])))
    by_class = {}
    for label, name in enumerate(LABELS):
        selected = [r for r in positive if r["native_main_gold"] == label]
        by_class[name] = {"positive_supported_rows": len(selected),
                          "character_f1": statistics.mean(character_f1(r["gold_raw_indices"], r["predicted_raw_indices"]) for r in selected) if selected else None}
    return {"positive_gold_rows": len(positive), "empty_gold_rows": len(empty),
            "positive_only_mean_precision": statistics.mean(prs) if prs else None,
            "positive_only_mean_recall": statistics.mean(recalls) if recalls else None,
            "positive_only_micro_character_prf": {**totals, **counts_prf(totals)},
            "mean_predicted_to_gold_character_count_ratio": statistics.mean(ratios) if ratios else None,
            "mean_coverage_only_character_f1_upper_bound": statistics.mean(ceilings) if ceilings else None,
            "upper_bound_scope": "Given retained nonspace characters, ignoring subword granularity; not necessarily attainable",
            "positive_rows_without_any_prediction": sum(not r["predicted_raw_indices"] for r in positive),
            "empty_gold_false_positive_rows": sum(bool(r["predicted_raw_indices"]) for r in empty),
            "by_native_class": by_class,
            "empty_prediction_baseline_both_empty_1": len(empty) / len(supported) if supported else None}


def validate_span_rows(records, rows):
    if [r["row_id"] for r in records] != [r["row_id"] for r in rows]:
        raise ValueError("Span row order mismatch")
    for record, row in zip(records, rows):
        known = row["span_diagnostic"]["safe_unique_projection"]
        gold = sorted({i for start, end in row["raw_span_intervals"] or [] for i in range(start, end)}) if known else None
        if (record["split"] != "dev" or record["group_id"] != row["group_id"]
                or record["native_main_gold"] != row["main_label"] or record["gold_available"] != known
                or record["gold_raw_indices"] != gold or record["raw_length"] != len(row["text"])):
            raise ValueError("Span gold/group differs from the frozen raw source")
        active, labels = record["active_token_positions"], record["predicted_active_subword_labels"]
        if len(active) != len(labels) or any(type(v) is not int or v not in (0, 1) for v in labels):
            raise ValueError("Invalid exported span labels")
        full_labels = [0] * 256
        for position, label in zip(active, labels):
            full_labels[position] = label
        if project_prediction(record, full_labels) != record["predicted_raw_indices"]:
            raise ValueError("Span character predictions do not reproduce from subword labels")


def load_inputs():
    directory = ROOT / "experiments/vicorpreviews_native_v1"
    suite, lock = (read_json(directory / name) for name in ("suite_summary.json", "suite_lock.json"))
    state = read_json(directory / "queue_state.json")
    if not suite["complete"] or suite["smoke_only"] or suite["test_loaded"] or suite["completed_runs"] != 6 or state["state"] != "complete" or suite["lock"] != lock:
        raise ValueError("Require the complete locked six-run native dev suite")
    hashes = dict(lock["input_sha256"])
    def track(path, expected=None):
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Frozen input changed: {path}")
        hashes[str(path)] = digest
        return path
    for path, digest in list(hashes.items()):
        track(Path(path), digest)
    for name in ("suite_summary.json", "suite_lock.json", "queue_state.json"):
        track(directory / name)
    if any(importlib.metadata.version(k) != v for k, v in lock["expected"]["environment"].items()):
        raise ValueError("Native runtime differs from the frozen evaluation")
    configs = {a: read_json(directory / "resolved_configs" / f"{a}.json") for a in ARMS}
    views, fingerprints, data_hash = read_native_views(configs["m0"])
    if fingerprints != lock["expected"]["subset_fingerprints"] or data_hash != lock["expected"]["data_manifest_sha256"]:
        raise ValueError("Native data identities changed")
    predictions, probabilities, runs, span_records = {}, {}, {}, {}
    reference_projection = None
    gold = np.asarray([r["main_label"] for r in views["dev"]])
    for seed in SEEDS:
        pair = {}
        for arm in ARMS:
            folder = directory / arm / f"multitask_seed{seed}"
            path = track(directory / "resolved_configs" / f"{arm}.json")
            metadata, result = validate_run(folder, path, configs[arm], seed, False, lock["expected"])
            pair[arm] = metadata
            for name in ("metadata.json", "result.json", "history.json"):
                track(folder / name)
            track(folder / "best_model.pt", result["selected_model_sha256"])
            path = track(folder / "dev_predictions.jsonl", result["dev_predictions_sha256"])
            entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            values = align_predictions(entries, views["dev"])
            score = metrics(gold, values)
            verify_score(score, result["primary_dev"])
            mapping = {r["row_id"]: r for r in entries}
            probs = np.asarray([mapping[r["row_id"]]["probabilities"] for r in views["dev"]])
            if not np.array_equal(probs.argmax(1), values):
                raise ValueError("Probability argmax differs from saved classification")
            path = track(folder / "span_dev_predictions.jsonl", result["native_span_dev"]["prediction_sha256"])
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            validate_span_rows(records, views["dev"])
            projection = [{k: v for k, v in r.items() if k not in ("predicted_active_subword_labels", "predicted_raw_indices")} for r in records]
            if reference_projection is not None and projection != reference_projection:
                raise ValueError("Span gold/projection changed across runs")
            reference_projection = projection
            key = (arm, seed)
            predictions[key], probabilities[key], span_records[key] = values, probs, records
            runs[key] = {"score": score, "history": read_json(folder / "history.json"), "best_epoch": result["best_epoch"],
                         "span_summary": result["native_span_dev"], "span_details": span_details(records),
                         "calibration": calibration(gold, probs), "elapsed_seconds": result["elapsed_seconds"]}
            print(f"Verified native {arm}/seed{seed}: primary, raw-gold, projection, span metrics and initialization", flush=True)
        compare_pair_metadata(pair["m0"], pair["ms"])
    for entry in suite["summary"]:
        values = [runs[entry["arm"], s]["score"]["macro_f1"] for s in SEEDS]
        if abs(statistics.mean(values) - entry["metrics"]["macro_f1"]["mean"]) > 1e-12 or abs(statistics.stdev(values) - entry["metrics"]["macro_f1"]["sample_sd"]) > 1e-12:
            raise ValueError("Native suite mean/SD differs from predictions")
    return views, predictions, probabilities, runs, span_records, hashes


def analyze(views, predictions, probabilities, runs, records, replicates, sampling_seed):
    rows = views["dev"]
    gold = np.asarray([r["main_label"] for r in rows])
    summary = {}
    for arm in ARMS:
        scores = [runs[arm, s]["score"] for s in SEEDS]
        matrices = np.asarray([s["confusion_matrix"] for s in scores])
        stack = np.stack([predictions[arm, s] for s in SEEDS])
        summary[arm] = {
            "macro_f1": describe([s["macro_f1"] for s in scores]),
            "macro_f1_by_seed": {str(s): runs[arm, s]["score"]["macro_f1"] for s in SEEDS},
            "accuracy": describe([s["accuracy"] for s in scores]),
            "classes": {name: {key: describe([s[key][label] for s in scores]) for key in ("precision", "recall", "f1")} for label, name in enumerate(LABELS)},
            "mean_confusion_matrix": matrices.mean(0).tolist(),
            "error_counts": {"off_to_clean": float(matrices[:, 1, 0].mean()), "hate_to_clean": float(matrices[:, 2, 0].mean()),
                             "clean_to_harmful": float(matrices[:, 0, 1:].sum(1).mean()),
                             "hate_to_offensive": float(matrices[:, 2, 1].mean()), "offensive_to_hate": float(matrices[:, 1, 2].mean())},
            "persistent_wrong": {name: int(((gold == label) & (stack != gold).all(0)).sum()) for label, name in enumerate(LABELS)},
            "persistent_harmful_to_clean": {name: int(((gold == label) & (stack == 0).all(0)).sum()) for label, name in enumerate(LABELS) if label != 0},
            "best_epochs": {str(s): runs[arm, s]["best_epoch"] for s in SEEDS},
            "epoch_curve": [{"epoch": e, "drw_active": runs[arm, 42]["history"][e - 1]["drw_active"],
                             "macro_f1": describe([runs[arm, s]["history"][e - 1]["primary_dev"]["macro_f1"] for s in SEEDS])} for e in range(1, 6)],
            "epoch4_minus_epoch3": describe([runs[arm, s]["history"][3]["primary_dev"]["macro_f1"] - runs[arm, s]["history"][2]["primary_dev"]["macro_f1"] for s in SEEDS]),
            "calibration": {key: describe([runs[arm, s]["calibration"][key] for s in SEEDS]) for key in runs[arm, 42]["calibration"]},
            "span_metrics": {key: describe([runs[arm, s]["span_summary"][key] for s in SEEDS]) for key in
                             ("positive_gold_mean_character_f1", "empty_gold_false_positive_rate", "positive_gold_any_prediction_recall")},
            "span_diagnostics": {key: describe([runs[arm, s]["span_details"][key] for s in SEEDS]) for key in
                                 ("positive_only_mean_precision", "positive_only_mean_recall", "mean_predicted_to_gold_character_count_ratio",
                                  "mean_coverage_only_character_f1_upper_bound", "positive_rows_without_any_prediction", "empty_gold_false_positive_rows")},
            "span_by_native_class": {name: {"positive_supported_rows": runs[arm, 42]["span_details"]["by_native_class"][name]["positive_supported_rows"],
                                            "character_f1": describe([runs[arm, s]["span_details"]["by_native_class"][name]["character_f1"] for s in SEEDS])
                                            if runs[arm, 42]["span_details"]["by_native_class"][name]["positive_supported_rows"] else None} for name in LABELS},
        }
    deltas = [runs["ms", s]["score"]["macro_f1"] - runs["m0", s]["score"]["macro_f1"] for s in SEEDS]
    vector_deltas = score_matrices(np.asarray([runs["ms", s]["score"]["confusion_matrix"] for s in SEEDS])) - score_matrices(np.asarray([runs["m0", s]["score"]["confusion_matrix"] for s in SEEDS]))
    contrast = {**describe(deltas), "by_seed": dict(zip(map(str, SEEDS), deltas)), "positive_seeds": sum(d > 0 for d in deltas),
                "leave_one_seed_out": {str(s): statistics.mean(deltas[:i] + deltas[i + 1:]) for i, s in enumerate(SEEDS)},
                "mean_metric_deltas": dict(zip(METRIC_NAMES, vector_deltas.mean(0).tolist())),
                "sign_flip_diagnostic": sign_flip_diagnostic(deltas),
                "transitions": {str(s): transitions(gold, predictions["m0", s], predictions["ms", s]) for s in SEEDS},
                "stable_cases": case_comparison(gold, np.stack([predictions["m0", s] for s in SEEDS]), np.stack([predictions["ms", s] for s in SEEDS]))}
    stack = np.stack([predictions[a, s] for a in ARMS for s in SEEDS])
    reference = records["ms", 42]
    masks = {"known_gold_and_projection": np.asarray([r["gold_available"] and r["projection_issue"] is None for r in reference]),
             "unknown_span_gold": np.asarray([not r["gold_available"] for r in reference]),
             "truncated": np.asarray([r["truncated"] for r in reference]),
             "has_placeholders": np.asarray(["[PERSON]" in r["text"] or "[COMPANY]" in r["text"] for r in rows])}
    cohorts = {}
    for name, mask in masks.items():
        cohorts[name] = {"rows": int(mask.sum()), "support": np.bincount(gold[mask], minlength=3).tolist(),
                         "gold_class_recall": {arm: {label: describe([float((predictions[arm, s][mask & (gold == i)] == i).mean()) for s in SEEDS])
                                                      if (mask & (gold == i)).any() else None for i, label in enumerate(LABELS)} for arm in ARMS},
                         "note": "Posthoc descriptive cohort; no causal attribution or population error prevalence"}
    coverage = {k: runs["ms", 42]["span_summary"][k] for k in ("rows_all_official_dev", "gold_known_rows", "gold_unknown_rows",
                 "gold_known_projection_supported_rows", "positive_gold_supported_rows", "empty_gold_supported_rows", "projection_failure_rows_all_dev")}
    return {"scope": "Six paired native ViCorpReviews DEV runs; posthoc dev-selected checkpoints",
            "test_loaded": False, "new_training_started": False, "human_error_tags_inferred": False,
            "all_six_primary_and_span_metrics_reproduced": True, "seeds": list(SEEDS), "dev_rows": len(rows),
            "support": np.bincount(gold, minlength=3).tolist(), "summary": summary, "ms_minus_m0": contrast,
            "persistent_wrong_all_six": {name: int(((gold == i) & (stack != gold).all(0)).sum()) for i, name in enumerate(LABELS)},
            "persistent_harmful_to_clean_all_six": {name: int(((gold == i) & (stack == 0).all(0)).sum()) for i, name in enumerate(LABELS) if i != 0},
            "span_coverage": coverage, "cohorts_descriptive": cohorts,
            "bootstrap": cluster_bootstrap(gold, [r["group_id"] for r in rows], predictions, replicates, sampling_seed)}


def report_markdown(r):
    lines = ["# ViCorpReviews Native: Six-Run Development Analysis", "",
             "Verified paired initializations, data, checkpoints, primary and span prediction exports for all six runs.",
             "Native adaptation: no ViHSD trained checkpoint, test inference, new training or human error tags.", "",
             "## Classification", "", "| Arm | Macro-F1 +/- SD | OFF precision | OFF recall | OFF F1 | HATE precision | HATE recall | HATE F1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, s in r["summary"].items():
        v = s["macro_f1"]
        lines.append(f"| {arm.upper()} | {v['mean']:.4f} +/- {v['sample_sd']:.4f} | " + " | ".join(
            f"{s['classes'][label][key]['mean']:.4f}" for label in ("OFFENSIVE", "HATE") for key in ("precision", "recall", "f1")) + " |")
    c, ci = r["ms_minus_m0"], r["bootstrap"]["mean_over_fixed_seeds"]["macro_f1"]
    lines += ["", "## Paired Difference", "", f"MS-M0 mean Macro-F1 delta: {c['mean']:+.5f}; conditional clustered-dev 95% interval [{ci[0]:+.5f}, {ci[1]:+.5f}].",
              "Seed differences: " + json.dumps(c["by_seed"]),
              f"Exploratory exact two-sided sign-flip p={c['sign_flip_diagnostic']['p_two_sided']:.2f}.",
              f"{r['bootstrap']['replicates']} paired resamples of {r['bootstrap']['groups']} near/equal-input components, stratified by gold-label signature.",
              "All rows of a sampled component stay together. Fixed selected checkpoints and three seeds; no selection/multiplicity correction or independent confirmation.", "",
              "## Error Counts", "", "Mean counts per run on CLEAN=1307/OFF=405/HATE=408; categories are native labels.", "",
              "| Arm | OFF -> CLEAN | HATE -> CLEAN | CLEAN -> harmful | HATE -> OFF | OFF -> HATE |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm, s in r["summary"].items():
        lines.append(f"| {arm.upper()} | " + " | ".join(f"{s['error_counts'][key]:.2f}" for key in
                      ("off_to_clean", "hate_to_clean", "clean_to_harmful", "hate_to_offensive", "offensive_to_hate")) + " |")
    lines += ["", "Persistent harmful-to-CLEAN across all six runs: " + json.dumps(r["persistent_harmful_to_clean_all_six"]),
              "Persistent wrong class across all six runs: " + json.dumps(r["persistent_wrong_all_six"]), "",
              "## Span Quality And Coverage", "", "Coverage: " + json.dumps(r["span_coverage"]),
              "Unknown gold is not empty gold. Failed projection is not an empty prediction. Full raw gold includes whitespace and truncation.", "",
              "| Arm | Positive-only character F1 | Mean positive precision | Mean positive recall | Empty-gold FPR | Any-positive recall | Predicted/gold char count ratio |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, s in r["summary"].items():
        lines.append(f"| {arm.upper()} | {s['span_metrics']['positive_gold_mean_character_f1']['mean']:.4f} | "
                     f"{s['span_diagnostics']['positive_only_mean_precision']['mean']:.4f} | {s['span_diagnostics']['positive_only_mean_recall']['mean']:.4f} | "
                     f"{s['span_metrics']['empty_gold_false_positive_rate']['mean']:.4f} | {s['span_metrics']['positive_gold_any_prediction_recall']['mean']:.4f} | "
                     f"{s['span_diagnostics']['mean_predicted_to_gold_character_count_ratio']['mean']:.2f} |")
    upper = r["summary"]["ms"]["span_diagnostics"]["mean_coverage_only_character_f1_upper_bound"]["mean"]
    lines += ["", f"Mean positive-character coverage-only upper bound: {upper:.4f}. This ignores token granularity and is not necessarily attainable.",
              "M0 has an unsupervised span head: it is a diagnostic, not a trained span baseline or evidence of method novelty.",
              "Supported phrase-offset agreement is not asserted to equal an official benchmark or explanation faithfulness.", "",
              "## Training Horizon", "", "| Arm | Best epochs 42/2024/3407 | Epoch 3 mean | Epoch 4 mean | Epoch 5 mean | Epoch4-3 |",
              "|---|---|---:|---:|---:|---:|"]
    for arm, s in r["summary"].items():
        lines.append(f"| {arm.upper()} | " + "/".join(str(x) for x in s["best_epochs"].values()) + " | "
                     + " | ".join(f"{s['epoch_curve'][e-1]['macro_f1']['mean']:.4f}" for e in (3, 4, 5))
                     + f" | {s['epoch4_minus_epoch3']['mean']:+.4f} |")
    lines += ["", "DRW starts at epoch4. A coincident change cannot separate weighting effects from continued training, LR schedule or overfitting.",
              "All six runs peak before epoch5. No evidence here that simply extending the favored arm would resolve the problem.", "",
              "## Traceability", "", "analysis.json includes paired transitions, group bootstrap, class/cohort diagnostics and calibration.",
              "dev_case_predictions.csv contains opaque row IDs and predictions without review text. Original inputs remain hash-verified.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--sampling-seed", type=int, default=131017)
    args = parser.parse_args()
    views, predictions, probabilities, runs, records, hashes = load_inputs()
    report = analyze(views, predictions, probabilities, runs, records, args.bootstrap_replicates, args.sampling_seed)
    report["provenance"] = {"input_sha256": hashes, "script_sha256": sha256(Path(__file__)), "numpy_version": np.__version__,
                            "helpers_sha256": {p: sha256(ROOT / p) for p in ("tools/analyze_aux_ablation.py", "tools/analyze_content_controls.py")}}
    if any(sha256(Path(path)) != digest for path, digest in hashes.items()):
        raise ValueError("An input changed during analysis")
    path = DESTINATION / "analysis.json"
    if path.exists() and read_json(path) != report:
        raise ValueError("Analysis differs; use a new versioned output")
    write_json(path, report)
    (DESTINATION / "REPORT.md").write_text(report_markdown(report), encoding="utf-8")
    case_rows = []
    for i, row in enumerate(views["dev"]):
        item = {"row_id": row["row_id"], "group_id": row["group_id"], "gold": row["main_label"],
                "span_gold_available": records["ms", 42][i]["gold_available"],
                "span_projection_supported": records["ms", 42][i]["projection_issue"] is None}
        item.update({f"{a}_{s}": int(predictions[a, s][i]) for a in ARMS for s in SEEDS})
        for a in ARMS:
            item[f"{a}_correct_seed_votes"] = sum(int(predictions[a, s][i] == row["main_label"]) for s in SEEDS)
        case_rows.append(item)
    write_csv(DESTINATION / "dev_case_predictions.csv", case_rows, list(case_rows[0]))
    print(json.dumps({"output": str(DESTINATION), "verified_inputs": len(hashes), "macro_f1_delta": report["ms_minus_m0"]["mean"],
                      "conditional_ci": report["bootstrap"]["mean_over_fixed_seeds"]["macro_f1"],
                      "persistent_harmful_to_clean": report["persistent_harmful_to_clean_all_six"], "test_loaded": False}, indent=2))


if __name__ == "__main__":
    main()
