from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json, sha256, within, write_csv, write_json

ARMS = ("m0", "mt", "ms", "mts")
SEEDS = (42, 2024, 3407)
LABELS = ("CLEAN", "OFFENSIVE", "HATE")
CONTRASTS = (("mt", "m0"), ("ms", "m0"), ("mts", "m0"),
             ("mts", "mt"), ("mts", "ms"))
NON_TRAINING = {"experiment_id", "output_dir", "smoke_output_dir", "variants"}


def metrics(gold, predictions):
    gold, predictions = np.asarray(gold), np.asarray(predictions)
    if (gold.ndim != 1 or predictions.shape != gold.shape or not len(gold)
            or not np.isin(gold, range(3)).all() or not np.isin(predictions, range(3)).all()):
        raise ValueError("Invalid three-class prediction arrays")
    cm = np.bincount(3 * gold + predictions, minlength=9).reshape(3, 3)
    tp, support, predicted = cm.diagonal(), cm.sum(1), cm.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(3), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(3), where=support != 0)
    denominator = support + predicted
    f1 = np.divide(2 * tp, denominator, out=np.zeros(3), where=denominator != 0)
    return {"macro_f1": float(f1.mean()), "accuracy": float(tp.sum() / len(gold)),
            "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
            "support": support.tolist(), "confusion_matrix": cm.tolist()}


def align_predictions(entries, rows):
    mapping = {entry["row_id"]: entry for entry in entries}
    if len(mapping) != len(entries) or set(mapping) != {row["row_id"] for row in rows}:
        raise ValueError("Duplicate, missing or extra prediction IDs")
    ordered = [mapping[row["row_id"]] for row in rows]
    for row, entry in zip(rows, ordered):
        if entry["gold"] != row["main_label"] or entry["group_id"] != row["group_id"]:
            raise ValueError("Prediction gold/group mismatch")
        if type(entry["prediction"]) is not int or entry["prediction"] not in range(3):
            raise ValueError("Invalid predicted class")
    return np.asarray([entry["prediction"] for entry in ordered], dtype=np.int64)


def sign_flip_diagnostic(deltas):
    values = np.asarray(deltas, dtype=float)
    observed = abs(values.mean())
    randomized = [abs(np.mean(values * signs))
                  for signs in itertools.product((-1, 1), repeat=len(values))]
    return {"p_two_sided": sum(value >= observed - 1e-12 for value in randomized) / len(randomized),
            "minimum_possible_two_sided_p": 2 / len(randomized),
            "assumption": "Paired seed differences are sign-exchangeable under the null; exploratory only"}


def transitions(gold, control, candidate):
    output = {}
    for label, name in enumerate(LABELS):
        mask = gold == label
        old, new = control[mask], candidate[mask]
        output[name] = {
            "support": int(mask.sum()),
            "rescued_exact_class": int(((old != label) & (new == label)).sum()),
            "regressed_exact_class": int(((old == label) & (new != label)).sum()),
            "both_wrong": int(((old != label) & (new != label)).sum()),
            "old_prediction_by_new_prediction": np.bincount(3 * old + new, minlength=9).reshape(3, 3).tolist(),
        }
    return output


def bootstrap(gold, groups, predictions, replicates, seed):
    if len(set(groups)) != len(groups):
        raise ValueError("This stratified bootstrap requires unique independent text groups")
    if replicates < 100:
        raise ValueError("Too few bootstrap replicates")
    strata = [np.flatnonzero(gold == label) for label in range(3)]
    if any(not len(indices) for indices in strata):
        raise ValueError("All three classes are required for the main bootstrap")
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, len(ARMS), len(SEEDS), 4))
    # One paired row draw is shared by every arm and seed. Seeds are not extra rows.
    for replicate in range(replicates):
        indices = np.concatenate([rng.choice(values, size=len(values), replace=True) for values in strata])
        sampled_gold = gold[indices]
        for arm_index, arm in enumerate(ARMS):
            for seed_index, training_seed in enumerate(SEEDS):
                score = metrics(sampled_gold, predictions[arm, training_seed][indices])
                draws[replicate, arm_index, seed_index] = [score["macro_f1"], *score["f1"]]
    result = {}
    for candidate, control in CONTRASTS:
        delta = draws[:, ARMS.index(candidate)] - draws[:, ARMS.index(control)]
        result[f"{candidate}-{control}"] = {
            "mean_over_fixed_seeds": {
                name: np.quantile(delta.mean(1)[:, index], [0.025, 0.975]).tolist()
                for index, name in enumerate(("macro_f1", *LABELS))},
            "macro_f1_by_seed": {str(training_seed): np.quantile(delta[:, index, 0], [0.025, 0.975]).tolist()
                                 for index, training_seed in enumerate(SEEDS)},
        }
    interaction = draws[:, 3, :, 0] - draws[:, 1, :, 0] - draws[:, 2, :, 0] + draws[:, 0, :, 0]
    result["interaction"] = np.quantile(interaction.mean(1), [0.025, 0.975]).tolist()
    return {"replicates": replicates, "random_seed": seed, "percentile": [2.5, 97.5],
            "unit": "Unique primary-dev text group, stratified by gold class",
            "interpretation": "Conditional on these selected checkpoints and three fixed training seeds; "
                              "NOT a training-seed CI, a selection-corrected CI or independent confirmation",
            "multiple_comparisons_adjusted": False, "contrasts": result}


def load_inputs():
    directory = ROOT / "experiments/aux_ablation_v1"
    suite = read_json(directory / "suite_summary.json")
    lock = read_json(directory / "suite_lock.json")
    if (not suite["complete"] or suite["smoke_only"] or suite["test_loaded"]
            or suite["completed_runs_including_reference"] != 12 or suite["lock"] != lock):
        raise ValueError("The full matched development suite is not complete/locked")
    hashes = {}

    def track(path, expected=None):
        path = within(ROOT, path)
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Frozen input changed: {path}")
        hashes[str(path.relative_to(ROOT))] = digest
        return path

    track(directory / "suite_summary.json")
    track(directory / "suite_lock.json")
    master = lock["master"]
    track(ROOT / "configs/aux_ablation_v1.json", lock["config_sha256"])
    base = read_json(track(ROOT / master["base_config"], lock["base_config_sha256"]))
    track(ROOT / master["protocol"], lock["protocol_sha256"])
    for name, digest in {**lock["code_sha256"], **lock["runner_sha256"]}.items():
        track(ROOT / name, digest)
    manifest = read_json(track(ROOT / base["data_dir"] / "manifest.json", lock["data_manifest_sha256"]))
    if any(manifest[key] for key in ("test_texts_exported", "test_labels_used",
                                     "cross_task_train_dev_group_overlap", "train_test_group_overlap")):
        raise ValueError("Protected split flags do not pass")
    views = {}
    for name, entry in manifest["files"].items():
        path = track(ROOT / entry["path"], entry["sha256"])
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows.sort(key=lambda row: hashlib.sha256(f"{base['subset_seed']}:{row['row_id']}".encode()).hexdigest())
        fingerprint = hashlib.sha256(json.dumps([row["row_id"] for row in rows]).encode()).hexdigest()
        if fingerprint != lock["subset_fingerprints"][name] or len(rows) != entry["rows"]:
            raise ValueError("Row count/fingerprint changed")
        views[name] = rows
    train_groups = {row["group_id"] for row in views["train"]}
    if any(row["group_id"] in train_groups for name, rows in views.items() if name != "train" for row in rows):
        raise ValueError("Cross-task train/dev overlap")
    readiness = read_json(track(ROOT / master["readiness_path"]))
    for name, digest in readiness["cache_sha256"].items():
        track(ROOT / name, digest)
    predictions, runs = {}, {}
    for arm in ARMS:
        config_path = track(directory / "resolved_configs" / f"{arm}.json", lock["arm_config_sha256"][arm])
        config = read_json(config_path)
        for training_seed in SEEDS:
            folder = (ROOT / master["reference_dir"] if arm == "mts" else directory / arm) / f"multitask_seed{training_seed}"
            reference = lock["reference_mts"][str(training_seed)]["files"] if arm == "mts" else {}
            if reference:
                track(folder / "best_model.pt", reference["best_model.pt"])
            meta = read_json(track(folder / "metadata.json", reference.get("metadata.json")))
            result = read_json(track(folder / "result.json", reference.get("result.json")))
            history = read_json(track(folder / "history.json"))
            expected_config_hash = lock["base_config_sha256"] if arm == "mts" else sha256(config_path)
            checks = {"config_sha256": expected_config_hash, "code_sha256": lock["code_sha256"],
                      "environment": lock["environment"], "data_manifest_sha256": lock["data_manifest_sha256"],
                      "subset_fingerprints": lock["subset_fingerprints"], "seed": training_seed,
                      "variant": "multitask", "smoke_only": False, "test_loaded": False,
                      "parameters": lock["parameters"], "trainable_parameters": lock["trainable_parameters"]}
            if any(meta.get(key) != value for key, value in checks.items()):
                raise ValueError("Matched run metadata mismatch")
            normalized = lambda value: {key: item for key, item in value.items() if key not in NON_TRAINING}
            if normalized(meta["config"]) != normalized(config):
                raise ValueError("Run configuration mismatch")
            if (result["seed"] != training_seed or result["variant"] != "multitask" or result["test_loaded"]
                    or result["smoke_only"] or result["updates_completed"] != meta["updates_per_epoch"] * config["epochs"]):
                raise ValueError("Run incomplete or not development-only")
            path = track(folder / "dev_predictions.jsonl", result["dev_predictions_sha256"])
            if reference.get("dev_predictions.jsonl", sha256(path)) != sha256(path):
                raise ValueError("Reference predictions changed")
            entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            values = align_predictions(entries, views["dev"])
            score = metrics([row["main_label"] for row in views["dev"]], values)
            published = result["primary_dev"]
            if (score["confusion_matrix"] != published["confusion_matrix"]
                    or abs(score["macro_f1"] - published["macro_f1"]) > 1e-12
                    or abs(score["accuracy"] - published["accuracy"]) > 1e-12
                    or any(abs(score[field][label] - published["per_class"][label][field]) > 1e-12
                           for field in ("precision", "recall", "f1") for label in range(3))):
                raise ValueError("Saved primary metrics do not reproduce")
            if [entry["epoch"] for entry in history] != list(range(1, config["epochs"] + 1)):
                raise ValueError("Training history is incomplete")
            best = max(history, key=lambda entry: entry["primary_dev"]["macro_f1"])
            if best["epoch"] != result["best_epoch"] or abs(best["primary_dev"]["macro_f1"] - score["macro_f1"]) > 1e-12:
                raise ValueError("Checkpoint selection/history mismatch")
            predictions[arm, training_seed] = values
            runs[arm, training_seed] = {"score": score, "best_epoch": result["best_epoch"],
                                      "history": history, "elapsed_seconds": result["elapsed_seconds"]}
    return views, predictions, runs, hashes


def describe(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def coverage(rows):
    return {name: {
        "rows": sum(row["main_label"] == label for row in rows),
        "target_available": sum(row["main_label"] == label and any(value != -100 for value in row["target_labels"]) for row in rows),
        "span_available_raw": sum(row["main_label"] == label and row["span_indices"] is not None for row in rows),
        "both_available_raw": sum(row["main_label"] == label and row["span_indices"] is not None
                                  and any(value != -100 for value in row["target_labels"]) for row in rows),
    } for label, name in enumerate(LABELS)}


def analyze(views, predictions, runs, replicates, sampling_seed):
    rows = views["dev"]
    gold = np.asarray([row["main_label"] for row in rows], dtype=np.int64)
    summary = {}
    for arm in ARMS:
        scores = [runs[arm, seed]["score"] for seed in SEEDS]
        cm = np.asarray([score["confusion_matrix"] for score in scores])
        stack = np.stack([predictions[arm, seed] for seed in SEEDS])
        summary[arm] = {
            "macro_f1": describe([score["macro_f1"] for score in scores]),
            "accuracy": describe([score["accuracy"] for score in scores]),
            "classes": {name: {field: describe([score[field][label] for score in scores])
                               for field in ("precision", "recall", "f1")}
                        for label, name in enumerate(LABELS)},
            "mean_confusion_matrix": cm.mean(0).tolist(),
            "mean_off_to_clean": float(cm[:, 1, 0].mean()),
            "mean_hate_to_clean": float(cm[:, 2, 0].mean()),
            "mean_clean_to_harmful": float(cm[:, 0, 1:].sum(1).mean()),
            "persistent_wrong_all_three_seeds": {name: int(((gold == label) & (stack != gold).all(0)).sum())
                                                 for label, name in enumerate(LABELS)},
            "persistent_harmful_to_clean_all_three_seeds": {
                name: int(((gold == label) & (stack == 0).all(0)).sum())
                for label, name in enumerate(LABELS) if label != 0},
            "best_epoch_by_seed": {str(seed): runs[arm, seed]["best_epoch"] for seed in SEEDS},
            "epochs": [{"epoch": epoch, "macro_f1": describe([runs[arm, seed]["history"][epoch - 1]["primary_dev"]["macro_f1"] for seed in SEEDS])}
                       for epoch in range(1, 6)],
        }
    contrasts = {}
    for candidate, control in CONTRASTS:
        deltas = [runs[candidate, seed]["score"]["macro_f1"] - runs[control, seed]["score"]["macro_f1"] for seed in SEEDS]
        contrasts[f"{candidate}-{control}"] = {
            **describe(deltas), "by_seed": dict(zip(map(str, SEEDS), deltas)),
            "positive_seeds": sum(value > 0 for value in deltas),
            "leave_one_seed_out_mean": {str(seed): statistics.mean(deltas[:index] + deltas[index + 1:]) for index, seed in enumerate(SEEDS)},
            "sign_flip_diagnostic": sign_flip_diagnostic(deltas),
            "transitions_by_seed": {str(seed): transitions(gold, predictions[control, seed], predictions[candidate, seed]) for seed in SEEDS},
        }
    interaction = [runs["mts", seed]["score"]["macro_f1"] - runs["mt", seed]["score"]["macro_f1"]
                   - runs["ms", seed]["score"]["macro_f1"] + runs["m0", seed]["score"]["macro_f1"] for seed in SEEDS]
    all_predictions = np.stack(list(predictions.values()))
    cohorts = {}
    for name, mask in {
        "primary_dev_with_any_raw_aux": np.asarray([any(value != -100 for value in row["target_labels"]) or row["span_indices"] is not None for row in rows]),
        "primary_dev_without_raw_aux": np.asarray([all(value == -100 for value in row["target_labels"]) and row["span_indices"] is None for row in rows]),
    }.items():
        cohorts[name] = {"rows": int(mask.sum()), "support": np.bincount(gold[mask], minlength=3).tolist(),
                         "macro_f1_by_arm": {arm: describe([metrics(gold[mask], predictions[arm, seed][mask])["macro_f1"] for seed in SEEDS]) for arm in ARMS}}
    return {"scope": "Posthoc exploratory primary-dev analysis; not final test or novelty evidence",
            "test_loaded": False, "new_training_started": False, "human_error_tags_inferred": False,
            "seeds": list(SEEDS), "dev_rows": len(rows), "support": np.bincount(gold, minlength=3).tolist(),
            "coverage": {name: coverage(views[name]) for name in ("train", "dev")},
            "coverage_note": "Raw availability is not aligned/truncation-safe usable token supervision",
            "summary": summary, "contrasts": contrasts,
            "interaction": {**describe(interaction), "by_seed": dict(zip(map(str, SEEDS), interaction))},
            "persistent_wrong_all_twelve_runs": {name: int(((gold == label) & (all_predictions != gold).all(0)).sum()) for label, name in enumerate(LABELS)},
            "persistent_harmful_to_clean_all_twelve_runs": {name: int(((gold == label) & (all_predictions == 0).all(0)).sum()) for label, name in enumerate(LABELS) if label != 0},
            "cohorts_descriptive_not_causal": cohorts,
            "bootstrap": bootstrap(gold, [row["group_id"] for row in rows], predictions, replicates, sampling_seed)}


def report_markdown(report):
    lines = ["# Auxiliary Supervision: Deep Development Analysis", "",
             "All 12 runs verified; three paired seeds per arm. MTS reuses the hash-verified historical runs.",
             "No new training, test inference, relabeling or dataset edits. This is posthoc development analysis.", "",
             "## Repeated-Run Results", "",
             "| Arm | Macro-F1 mean +/- SD | CLEAN F1 | OFF F1 | HATE F1 | Accuracy |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, values in report["summary"].items():
        score = values["macro_f1"]
        classes = [values["classes"][name]["f1"]["mean"] for name in LABELS]
        lines.append(f"| {arm.upper()} | {score['mean']:.4f} +/- {score['sample_sd']:.4f} | "
                     + " | ".join(f"{value:.4f}" for value in classes) + f" | {values['accuracy']['mean']:.4f} |")
    lines += ["", "M0 is the same multitask graph with both auxiliary weights zero, NOT the old PAC graph.", "",
              "## Paired Differences", "", "Differences are Macro-F1 percentage points (score delta times 100).", "",
              "| Contrast | Seed 42 | Seed 2024 | Seed 3407 | Mean | Conditional dev bootstrap 95% interval |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, values in report["contrasts"].items():
        interval = report["bootstrap"]["contrasts"][name]["mean_over_fixed_seeds"]["macro_f1"]
        lines.append(f"| {name} | " + " | ".join(f"{value * 100:+.3f}" for value in values["by_seed"].values())
                     + f" | {values['mean'] * 100:+.3f} | [{interval[0] * 100:+.3f}, {interval[1] * 100:+.3f}] |")
    lines += ["", "The bootstrap holds all three selected training seeds fixed and resamples the same dev rows for all arms/seeds.",
              "Class support is held fixed. Seeds are NOT pooled as independent observations. These intervals do not correct",
              "dev checkpoint/model selection or multiple comparisons and are NOT confirmatory significance evidence.",
              "With only three paired seed differences, a two-sided exact sign-flip diagnostic cannot yield p < 0.25.", "",
              "## Error Trade-Offs", "", "Counts are means per run on the same 2,390 dev rows, not totals across independent datasets.", "",
              "| Arm | OFF to CLEAN | HATE to CLEAN | CLEAN to harmful | OFF recall | HATE recall |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm, values in report["summary"].items():
        lines.append(f"| {arm.upper()} | {values['mean_off_to_clean']:.2f} | {values['mean_hate_to_clean']:.2f} | "
                     f"{values['mean_clean_to_harmful']:.2f} | {values['classes']['OFFENSIVE']['recall']['mean']:.4f} | "
                     f"{values['classes']['HATE']['recall']['mean']:.4f} |")
    lines += ["", "### MTS Versus M0: Corrected And Newly Wrong Predictions", "",
              "| Seed | Class | Corrected exact class | Newly wrong exact class | Net correct |",
              "|---|---|---:|---:|---:|"]
    for seed, classes in report["contrasts"]["mts-m0"]["transitions_by_seed"].items():
        for name, values in classes.items():
            rescued, regressed = values["rescued_exact_class"], values["regressed_exact_class"]
            lines.append(f"| {seed} | {name} | {rescued} | {regressed} | {rescued - regressed:+d} |")
    lines += ["", "MTS persistent harmful-to-CLEAN errors across its three seeds: "
              + json.dumps(report["summary"]["mts"]["persistent_harmful_to_clean_all_three_seeds"]) + ".",
              "Persistent harmful-to-CLEAN across all 12 matched runs: "
              + json.dumps(report["persistent_harmful_to_clean_all_twelve_runs"]) + ".",
              "These are disagreement counts against fixed gold, not evidence of semantic causes or incorrect gold.", "",
              "## Factorial Interaction", "",
              "Interaction = MTS - MT - MS + M0. Positive means super-additive under this metric/configuration, not causal reasoning."]
    for seed, value in report["interaction"]["by_seed"].items():
        lines.append(f"- Seed {seed}: {value * 100:+.3f} percentage points.")
    interval = report["bootstrap"]["contrasts"]["interaction"]
    lines += [f"- Mean: {report['interaction']['mean'] * 100:+.3f}; conditional dev interval "
              f"[{interval[0] * 100:+.3f}, {interval[1] * 100:+.3f}].", "",
              "The interaction changes sign between seeds. Do not claim consistent synergy or diagnosed gradient conflict.", "",
              "## Training Horizon", "", "| Arm | Best epochs for 42 / 2024 / 3407 | Epoch 4 mean | Epoch 5 mean |", "|---|---|---:|---:|"]
    for arm, values in report["summary"].items():
        epochs = " / ".join(str(value) for value in values["best_epoch_by_seed"].values())
        lines.append(f"| {arm.upper()} | {epochs} | {values['epochs'][3]['macro_f1']['mean']:.4f} | {values['epochs'][4]['macro_f1']['mean']:.4f} |")
    lines += ["", "Training loss falls in some runs while dev degrades. Five epochs are not proved globally sufficient/insufficient.",
              "Extending training must match control/candidate schedules and budgets; do not only extend the favored arm.", "",
              "## Auxiliary Availability", "",
              "Raw availability below excludes neither alignment failures nor truncation. It is not usable token-label coverage.", "",
              "| Split | Class | Rows | Target available | Span available | Both available |", "|---|---|---:|---:|---:|---:|"]
    for split, classes in report["coverage"].items():
        for name, values in classes.items():
            lines.append(f"| {split} | {name} | {values['rows']} | {values['target_available']} | "
                         f"{values['span_available_raw']} | {values['both_available_raw']} |")
    lines += ["", "Availability is not an inference feature. Differences between annotated/unannotated cohorts are descriptive,",
              "not an intervention, and the annotated primary-dev cohort is small. Native target/span scores remain pending.", "",
              "## Decision", "",
              "Keep MTS as the working supervision reference. Do not freeze the final journal architecture or open test yet.",
              "Next: annotation-content/coverage controls, native dev metrics and blinded error review; then a guarded",
              "ViCorpReviews feasibility protocol with text-only controls and conservative phrase alignment.",
              "Only introduce reliability weighting/gradient mitigation after relevant diagnostics and nearest-method controls.",
              "A higher mean is not a new algorithm, a solved imbalance problem or independent-domain validation.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--sampling-seed", type=int, default=1711)
    args = parser.parse_args()
    views, predictions, runs, hashes = load_inputs()
    report = analyze(views, predictions, runs, args.bootstrap_replicates, args.sampling_seed)
    report["provenance"] = {"input_sha256": hashes, "analysis_script_sha256": sha256(Path(__file__)),
                            "numpy_version": np.__version__}
    if any(sha256(ROOT / name) != digest for name, digest in hashes.items()):
        raise ValueError("An input changed during analysis")
    destination = ROOT / "audits/aux_ablation_analysis_v1"
    path = destination / "analysis.json"
    if path.exists() and read_json(path) != report:
        raise ValueError("Analysis/config/code changed; use a new versioned output directory")
    write_json(path, report)
    (destination / "REPORT.md").write_text(report_markdown(report), encoding="utf-8")
    case_rows = []
    for index, row in enumerate(views["dev"]):
        values = {f"{arm}_{seed}": int(predictions[arm, seed][index]) for arm in ARMS for seed in SEEDS}
        case_rows.append({"row_id": row["row_id"], "group_id": row["group_id"], "gold": row["main_label"], **values})
    write_csv(destination / "dev_case_predictions.csv", case_rows, list(case_rows[0]))
    print(json.dumps({"output": str(destination), "inputs_verified_unchanged": len(hashes),
                      "test_loaded": False, "macro_f1": {arm: entry["macro_f1"] for arm, entry in report["summary"].items()},
                      "interaction": report["interaction"],
                      "persistent_harmful_to_clean_all_twelve_runs": report["persistent_harmful_to_clean_all_twelve_runs"]}, indent=2))


if __name__ == "__main__":
    main()
