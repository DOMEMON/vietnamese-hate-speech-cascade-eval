"""Audit all 18 matched development runs without training or model inference."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.analyze_aux_ablation import (
    LABELS, SEEDS, align_predictions, describe, load_inputs as load_factorial,
    metrics, sign_flip_diagnostic, transitions,
)
from tools.audit_common import ROOT, read_json, sha256, within, write_csv, write_json
from tools.run_aux_ablation import check_run

ARMS = ("m0", "mt", "ms", "mts", "tperm", "srand")
CONTRASTS = (("mts", "m0"), ("mts", "mt"), ("mts", "ms"),
             ("mts", "tperm"), ("mts", "srand"), ("tperm", "ms"), ("srand", "mt"))
BOOTSTRAP_METRICS = ("macro_f1", "CLEAN_f1", "OFFENSIVE_f1", "HATE_f1",
                     "OFFENSIVE_recall", "HATE_recall", "clean_false_positive_rate",
                     "harmful_to_clean_rate")
DESTINATION = ROOT / "audits/content_controls_analysis_v1"


def verify_score(score, stored):
    if score["confusion_matrix"] != stored["confusion_matrix"]:
        raise ValueError("Confusion matrix does not reproduce")
    for key in ("macro_f1", "accuracy"):
        if abs(score[key] - stored[key]) > 1e-12:
            raise ValueError("Primary metric does not reproduce")
    for label in range(3):
        for key in ("precision", "recall", "f1"):
            if abs(score[key][label] - stored["per_class"][label][key]) > 1e-12:
                raise ValueError("Per-class metric does not reproduce")


def load_inputs():
    views, predictions, runs, hashes = load_factorial()

    def track(path, expected=None):
        path = within(ROOT, path)
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Locked input changed: {path}")
        hashes[str(path.relative_to(ROOT))] = digest
        return path

    directory = ROOT / "experiments/content_controls_v1"
    suite = read_json(track(directory / "suite_summary.json"))
    lock = read_json(track(directory / "suite_lock.json"))
    state = read_json(track(directory / "queue_state.json"))
    if (not suite["complete"] or suite["smoke_only"] or suite["test_loaded"]
            or suite["completed_new_runs"] != 6 or suite["total_new_runs"] != 6
            or suite["lock"] != lock or state["state"] != "complete" or state["test_loaded"]):
        raise ValueError("Content-control queue must be complete and development-only")
    readiness = read_json(track(ROOT / lock["master"]["readiness_path"]))
    if readiness["lock"] != lock:
        raise ValueError("Readiness and suite lock differ")
    if not all(suite["bridge_equivalence"].get(key) for key in (
        "identical_predictions", "identical_scores", "identical_training_loss", "identical_selected_parameters")):
        raise ValueError("Original-label bridge has not passed")
    for name, digest in lock["input_sha256"].items():
        track(ROOT / name, digest)
    gold = np.asarray([row["main_label"] for row in views["dev"]], dtype=np.int64)
    for arm in ("tperm", "srand"):
        path = track(directory / "resolved_configs" / f"{arm}.json")
        config = read_json(path)
        if config["content_arm"] != arm or config["epochs"] != 5 or config["selection_metric"] != "primary_dev_macro_f1":
            raise ValueError("Unexpected intervention or selection protocol")
        for seed in SEEDS:
            folder = directory / arm / f"multitask_seed{seed}"
            metadata, result = check_run(folder, path, config, seed, False, lock["expected"], check_model=True)
            for name in ("metadata.json", "result.json", "history.json"):
                track(folder / name)
            entries = [json.loads(line) for line in track(
                folder / "dev_predictions.jsonl", result["dev_predictions_sha256"]
            ).read_text(encoding="utf-8").splitlines() if line.strip()]
            values = align_predictions(entries, views["dev"])
            score = metrics(gold, values)
            verify_score(score, result["primary_dev"])
            history = read_json(folder / "history.json")
            if [h["epoch"] for h in history] != list(range(1, 6)):
                raise ValueError("Incomplete history")
            best = max(history, key=lambda h: h["primary_dev"]["macro_f1"])
            if best["epoch"] != result["best_epoch"] or best["primary_dev"] != result["primary_dev"]:
                raise ValueError("Selected checkpoint/history mismatch")
            predictions[arm, seed] = values
            runs[arm, seed] = {"score": score, "best_epoch": result["best_epoch"],
                              "history": history, "elapsed_seconds": result["elapsed_seconds"]}
    # Checkpoints are fingerprinted, not loaded; this analysis reproduces saved predictions.
    for arm in ARMS:
        base = (ROOT / "experiments/full_dev_v1" if arm == "mts" else
                directory / arm if arm in ("tperm", "srand") else ROOT / "experiments/aux_ablation_v1" / arm)
        for seed in SEEDS:
            track(base / f"multitask_seed{seed}" / "best_model.pt")
    expected_fingerprints = read_json(ROOT / "experiments/aux_ablation_v1/suite_lock.json")["subset_fingerprints"]
    if lock["expected"]["subset_fingerprints"] != expected_fingerprints:
        raise ValueError("Matched data identities differ")
    by_arm = {entry["arm"]: entry for entry in suite["summary"]}
    if set(by_arm) != set(ARMS):
        raise ValueError("Expected six matched arms")
    for arm in ARMS:
        entry = by_arm[arm]
        values = [runs[arm, seed]["score"]["macro_f1"] for seed in SEEDS]
        if entry["runs"] != 3 or abs(entry["metrics"]["macro_f1"]["mean"] - statistics.mean(values)) > 1e-12:
            raise ValueError("Suite mean does not reproduce")
        if abs(entry["metrics"]["macro_f1"]["sample_sd"] - statistics.stdev(values)) > 1e-12:
            raise ValueError("Suite sample SD does not reproduce")
        for seed, value in zip(SEEDS, values):
            if abs(entry["metrics"]["macro_f1"]["by_seed"][str(seed)] - value) > 1e-12:
                raise ValueError("Suite seed score does not reproduce")
    preparation = read_json(track(ROOT / "audits/content_controls_preparation_v1.json"))
    return views, predictions, runs, hashes, preparation["diagnostics"]


def score_vector(score):
    cm = np.asarray(score["confusion_matrix"])
    return np.asarray([score["macro_f1"], *score["f1"], score["recall"][1], score["recall"][2],
                       cm[0, 1:].sum() / cm[0].sum(), cm[1:, 0].sum() / cm[1:].sum()])


def paired_bootstrap(gold, groups, predictions, replicates, sampling_seed):
    if replicates < 100 or len(groups) != len(gold) or len(set(groups)) != len(groups):
        raise ValueError("Require >=100 replicates and unique paired dev groups")
    strata = [np.flatnonzero(gold == label) for label in range(3)]
    if any(not len(values) for values in strata):
        raise ValueError("All gold classes must be present")
    if set(predictions) != {(arm, seed) for arm in ARMS for seed in SEEDS}:
        raise ValueError("Require all 18 matched prediction vectors")
    for value in predictions.values():
        metrics(gold, value)
    rng = np.random.default_rng(sampling_seed)
    draws = np.empty((replicates, len(ARMS), len(SEEDS), len(BOOTSTRAP_METRICS)))
    # Every checkpoint shares each stratified row draw; seeds do not multiply sample size.
    for replicate in range(replicates):
        indices = np.concatenate([rng.choice(values, len(values), replace=True) for values in strata])
        for arm_index, arm in enumerate(ARMS):
            for seed_index, seed in enumerate(SEEDS):
                draws[replicate, arm_index, seed_index] = score_vector(metrics(gold[indices], predictions[arm, seed][indices]))
    contrasts = {}
    for candidate, control in CONTRASTS:
        delta = draws[:, ARMS.index(candidate)] - draws[:, ARMS.index(control)]
        contrasts[f"{candidate}-{control}"] = {
            "mean_over_fixed_seeds": {key: np.quantile(delta.mean(1)[:, i], [0.025, 0.975]).tolist()
                                      for i, key in enumerate(BOOTSTRAP_METRICS)},
            "macro_f1_by_seed": {str(seed): np.quantile(delta[:, i, 0], [0.025, 0.975]).tolist()
                                 for i, seed in enumerate(SEEDS)},
        }
    return {
        "replicates": replicates, "sampling_seed": sampling_seed,
        "unit": "Unique primary-dev text group; gold-class stratified, shared draw across arms/seeds",
        "scope": "Conditional on fixed dev-selected checkpoints and three fixed training seeds",
        "checkpoint_selection_corrected": False, "multiple_comparisons_adjusted": False,
        "independent_confirmation": False, "contrasts": contrasts,
    }


def case_comparison(gold, control, candidate):
    old, new = np.asarray(control), np.asarray(candidate)
    if old.shape != new.shape or old.shape != (len(SEEDS), len(gold)):
        raise ValueError("Require three paired prediction rows")
    stable_rescue = (old != gold).all(0) & (new == gold).all(0)
    stable_regression = (old == gold).all(0) & (new != gold).all(0)
    stable_harmful_rescue = (gold != 0) & (old == 0).all(0) & (new != 0).all(0)
    stable_harmful_regression = (gold != 0) & (old != 0).all(0) & (new == 0).all(0)
    net = (new == gold).sum(0) - (old == gold).sum(0)
    return {name: {
        "stable_exact_rescues": int((stable_rescue & (gold == label)).sum()),
        "stable_exact_regressions": int((stable_regression & (gold == label)).sum()),
        "stable_harmful_detection_rescues": int((stable_harmful_rescue & (gold == label)).sum()),
        "stable_harmful_detection_regressions": int((stable_harmful_regression & (gold == label)).sum()),
        "net_correct_seed_votes_histogram": {str(value): int(((gold == label) & (net == value)).sum()) for value in range(-3, 4)},
    } for label, name in enumerate(LABELS)}


def analyze(views, predictions, runs, diagnostics, replicates, sampling_seed):
    rows = views["dev"]
    gold = np.asarray([r["main_label"] for r in rows], dtype=np.int64)
    summary = {}
    for arm in ARMS:
        scores = [runs[arm, seed]["score"] for seed in SEEDS]
        matrix = np.asarray([score["confusion_matrix"] for score in scores])
        stack = np.stack([predictions[arm, seed] for seed in SEEDS])
        vectors = np.stack([score_vector(score) for score in scores])
        summary[arm] = {
            "macro_f1": describe([s["macro_f1"] for s in scores]),
            "macro_f1_by_seed": {str(seed): runs[arm, seed]["score"]["macro_f1"] for seed in SEEDS},
            "accuracy": describe([s["accuracy"] for s in scores]),
            "classes": {name: {key: describe([s[key][label] for s in scores]) for key in ("precision", "recall", "f1")}
                        for label, name in enumerate(LABELS)},
            "mean_confusion_matrix": matrix.mean(0).tolist(),
            "mean_off_to_clean": float(matrix[:, 1, 0].mean()),
            "mean_hate_to_clean": float(matrix[:, 2, 0].mean()),
            "mean_clean_to_harmful": float(matrix[:, 0, 1:].sum(1).mean()),
            "clean_false_positive_rate": describe(vectors[:, 6].tolist()),
            "harmful_to_clean_rate": describe(vectors[:, 7].tolist()),
            "persistent_wrong_all_three_seeds": {name: int(((gold == label) & (stack != gold).all(0)).sum()) for label, name in enumerate(LABELS)},
            "persistent_harmful_to_clean_all_three_seeds": {name: int(((gold == label) & (stack == 0).all(0)).sum()) for label, name in enumerate(LABELS) if label != 0},
            "best_epoch_by_seed": {str(seed): runs[arm, seed]["best_epoch"] for seed in SEEDS},
            "epoch_curve": [{"epoch": epoch, "macro_f1": describe([runs[arm, seed]["history"][epoch - 1]["primary_dev"]["macro_f1"] for seed in SEEDS])}
                            for epoch in range(1, 6)],
        }
    contrasts = {}
    for candidate, control in CONTRASTS:
        deltas = [runs[candidate, seed]["score"]["macro_f1"] - runs[control, seed]["score"]["macro_f1"] for seed in SEEDS]
        metric_deltas = np.stack([score_vector(runs[candidate, seed]["score"]) - score_vector(runs[control, seed]["score"]) for seed in SEEDS])
        contrasts[f"{candidate}-{control}"] = {
            **describe(deltas), "by_seed": dict(zip(map(str, SEEDS), deltas)),
            "positive_seeds": sum(d > 0 for d in deltas),
            "leave_one_seed_out_mean": {str(seed): statistics.mean(deltas[:i] + deltas[i + 1:]) for i, seed in enumerate(SEEDS)},
            "sign_flip_diagnostic": sign_flip_diagnostic(deltas),
            "mean_metric_deltas": dict(zip(BOOTSTRAP_METRICS, metric_deltas.mean(0).tolist())),
            "macro_f1_class_contributions": {name: float(metric_deltas[:, 1 + label].mean() / 3) for label, name in enumerate(LABELS)},
            "transitions_by_seed": {str(seed): transitions(gold, predictions[control, seed], predictions[candidate, seed]) for seed in SEEDS},
            "stable_cases": case_comparison(gold, np.stack([predictions[control, seed] for seed in SEEDS]),
                                             np.stack([predictions[candidate, seed] for seed in SEEDS])),
        }
    stack = np.stack([predictions[arm, seed] for arm in ARMS for seed in SEEDS])
    persistent = {
        "wrong_all_eighteen_runs": {name: int(((gold == label) & (stack != gold).all(0)).sum()) for label, name in enumerate(LABELS)},
        "harmful_to_clean_all_eighteen_runs": {name: int(((gold == label) & (stack == 0).all(0)).sum()) for label, name in enumerate(LABELS) if label != 0},
    }
    return {
        "scope": "Posthoc matched development analysis; checkpoint/model selection uses this dev set",
        "test_loaded": False, "new_training_started": False, "human_error_tags_inferred": False,
        "all_eighteen_prediction_metrics_reproduced": True, "arms": list(ARMS), "seeds": list(SEEDS),
        "dev_rows": len(gold), "support": np.bincount(gold, minlength=3).tolist(),
        "summary": summary, "contrasts": contrasts, "persistent_cases": persistent,
        "intervention_diagnostics": diagnostics,
        "bootstrap": paired_bootstrap(gold, [r["group_id"] for r in rows], predictions, replicates, sampling_seed),
    }


def report_markdown(report):
    lines = ["# Annotation Content Controls: Eighteen-Run DEV Analysis", "",
             "All 18 runs use three paired seeds and the same multitask graph. Scores below are primary-dev scores.",
             "M0 has no auxiliary loss; MT target only; MS span only; MTS both true annotations.",
             "TPERM permutes targets within main class/availability; SRAND randomizes positive span positions at fixed counts.", "",
             "## Results", "", "| Arm | Macro-F1 mean +/- SD | CLEAN F1 | OFF F1 | HATE F1 | OFF recall | HATE recall |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, s in report["summary"].items():
        lines.append(f"| {arm.upper()} | {s['macro_f1']['mean']:.4f} +/- {s['macro_f1']['sample_sd']:.4f} | "
                     + " | ".join(f"{s['classes'][name]['f1']['mean']:.4f}" for name in LABELS)
                     + f" | {s['classes']['OFFENSIVE']['recall']['mean']:.4f} | {s['classes']['HATE']['recall']['mean']:.4f} |")
    lines += ["", "## Paired Contrasts", "", "Deltas and intervals are score units, not percentages.", "",
              "| Candidate-control | Seed 42 | Seed 2024 | Seed 3407 | Mean | Conditional dev bootstrap 95% interval |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, c in report["contrasts"].items():
        interval = report["bootstrap"]["contrasts"][name]["mean_over_fixed_seeds"]["macro_f1"]
        lines.append(f"| {name} | " + " | ".join(f"{d:+.5f}" for d in c["by_seed"].values())
                     + f" | {c['mean']:+.5f} | [{interval[0]:+.5f}, {interval[1]:+.5f}] |")
    lines += ["", "Bootstrap: 5,000 paired gold-stratified dev-group resamples, fixed selected checkpoints and seeds.",
              "No selection correction or multiple-comparison correction; these are exploratory conditional intervals.",
              "They do not establish independent confirmation or training-seed significance.", "",
              "## Where The Macro-F1 Difference Comes From", "",
              "Contribution = class F1 mean difference / 3. Contributions sum to the Macro-F1 mean difference.", "",
              "| Contrast | CLEAN contribution | OFF contribution | HATE contribution |",
              "|---|---:|---:|---:|"]
    for name in ("mts-m0", "mts-tperm", "mts-srand"):
        c = report["contrasts"][name]["macro_f1_class_contributions"]
        lines.append(f"| {name} | " + " | ".join(f"{c[label]:+.5f}" for label in LABELS) + " |")
    lines += ["", "## Safety-Relevant Error Counts", "", "Mean counts per run on fixed dev support CLEAN=2040/OFF=149/HATE=201.", "",
              "| Arm | OFF to CLEAN | HATE to CLEAN | CLEAN to harmful | Harmful to CLEAN rate |",
              "|---|---:|---:|---:|---:|"]
    for arm, s in report["summary"].items():
        lines.append(f"| {arm.upper()} | {s['mean_off_to_clean']:.2f} | {s['mean_hate_to_clean']:.2f} | {s['mean_clean_to_harmful']:.2f} | {s['harmful_to_clean_rate']['mean']:.4f} |")
    lines += ["", "## Exact-Class Rescues And Regressions", "",
              "| Contrast | Class | Mean corrected | Mean newly wrong | Net correct | Stable corrected in all three seeds | Stable regressed |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name in ("mts-m0", "mts-tperm", "mts-srand"):
        c = report["contrasts"][name]
        for label in LABELS:
            rescued = statistics.mean(t[label]["rescued_exact_class"] for t in c["transitions_by_seed"].values())
            regressed = statistics.mean(t[label]["regressed_exact_class"] for t in c["transitions_by_seed"].values())
            stable = c["stable_cases"][label]
            lines.append(f"| {name} | {label} | {rescued:.2f} | {regressed:.2f} | {rescued-regressed:+.2f} | {stable['stable_exact_rescues']} | {stable['stable_exact_regressions']} |")
    lines += ["", "Persistent harmful-to-CLEAN across all 18: " + json.dumps(report["persistent_cases"]["harmful_to_clean_all_eighteen_runs"]),
              "Persistent exact-class wrong across all 18: " + json.dumps(report["persistent_cases"]["wrong_all_eighteen_runs"]),
              "These are fixed-gold disagreement counts. Semantic causes and label validity require human review.", "",
              "## Training Horizon", "", "| Arm | Best epochs: 42 / 2024 / 3407 | Epoch 4 mean | Epoch 5 mean |", "|---|---|---:|---:|"]
    for arm, s in report["summary"].items():
        lines.append(f"| {arm.upper()} | " + " / ".join(str(v) for v in s["best_epoch_by_seed"].values())
                     + f" | {s['epoch_curve'][3]['macro_f1']['mean']:.4f} | {s['epoch_curve'][4]['macro_f1']['mean']:.4f} |")
    lines += ["", "## Interpretation Limits", "",
              "Controls preserve availability and counts but do not equalize task learnability or guarantee all semantic signal is removed.",
              "Random target permutations are within main class; random span masks can overlap real spans and retain empty negatives.",
              "A degradation with noise is not by itself proof that the model reasons about targets or provides faithful explanations.",
              "Same-source dev subsets are not independent-corpus validation. Native target/span evaluation is a separate report.",
              "Human error sheets remain unfilled by this analysis. No test labels, new training or dataset edits are used.", ""]
    return "\n".join(lines)


def case_rows(views, predictions):
    gold = np.asarray([r["main_label"] for r in views["dev"]])
    stacks = {arm: np.stack([predictions[arm, seed] for seed in SEEDS]) for arm in ARMS}
    output = []
    for i, row in enumerate(views["dev"]):
        item = {"row_id": row["row_id"], "group_id": row["group_id"], "gold": int(gold[i])}
        item.update({f"{arm}_{seed}": int(predictions[arm, seed][i]) for arm in ARMS for seed in SEEDS})
        item.update({f"{arm}_correct_seed_votes": int((stack[:, i] == gold[i]).sum()) for arm, stack in stacks.items()})
        item["harmful_to_clean_all_eighteen"] = bool(gold[i] != 0 and all((s[:, i] == 0).all() for s in stacks.values()))
        for control in ("m0", "tperm", "srand"):
            item[f"mts_minus_{control}_correct_votes"] = item["mts_correct_seed_votes"] - item[f"{control}_correct_seed_votes"]
        output.append(item)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--sampling-seed", type=int, default=121017)
    args = parser.parse_args()
    views, predictions, runs, hashes, diagnostics = load_inputs()
    report = analyze(views, predictions, runs, diagnostics, args.bootstrap_replicates, args.sampling_seed)
    report["provenance"] = {"input_sha256": hashes, "analysis_script_sha256": sha256(Path(__file__)),
                            "helper_sha256": sha256(ROOT / "tools/analyze_aux_ablation.py"), "numpy_version": np.__version__}
    if any(sha256(ROOT / name) != digest for name, digest in hashes.items()):
        raise ValueError("Input changed during analysis")
    path = DESTINATION / "analysis.json"
    if path.exists() and read_json(path) != report:
        raise ValueError("Analysis changed; use a new versioned script/output")
    write_json(path, report)
    (DESTINATION / "REPORT.md").write_text(report_markdown(report), encoding="utf-8")
    rows = case_rows(views, predictions)
    write_csv(DESTINATION / "dev_case_predictions.csv", rows, list(rows[0]))
    print(json.dumps({"output": str(DESTINATION), "inputs_verified": len(hashes), "runs": len(runs),
                      "persistent_cases": report["persistent_cases"],
                      "primary_intervals": {c: report["bootstrap"]["contrasts"][c]["mean_over_fixed_seeds"]["macro_f1"]
                                            for c in ("mts-tperm", "mts-srand")}, "test_loaded": False}, indent=2))


if __name__ == "__main__":
    main()
