"""Recompute development diagnostics from frozen predictions; no inference or test access."""
from collections import Counter
import json
import statistics

from audit_common import ROOT, read_json, sha256, write_json

VARIANTS = ("pac", "multitask", "target_attention")
SEEDS = (42, 2024, 3407)
TARGETS = ("individual", "groups", "religion", "race_ethnicity", "politics")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean_sd(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def main():
    base = ROOT / "experiments/full_dev_v1"
    summary = read_json(base / "suite_summary.json")
    assert summary["test_loaded"] is False and summary["smoke_only"] is False
    assert sha256(ROOT / "configs/full_dev_v1.json") == summary["config_sha256"]
    for relative_path, expected_hash in summary["code_sha256"].items():
        assert sha256(ROOT / relative_path) == expected_hash, relative_path
    data_dir = ROOT / "data/processed/pilot_v1"
    manifest = read_json(data_dir / "manifest.json")
    inputs = {"suite_summary": sha256(base / "suite_summary.json"), "manifest": sha256(data_dir / "manifest.json")}
    assert inputs["manifest"] == summary["data_manifest_sha256"]
    views = {}
    for name in ("train", "dev"):
        path = data_dir / f"{name}.jsonl"
        assert sha256(path) == manifest["files"][name]["sha256"]
        views[name] = rows(path)
    gold = {r["row_id"]: r["main_label"] for r in views["dev"]}
    assert len(gold) == len(views["dev"])
    predictions, outcomes, histories = {}, {}, {}
    for variant in VARIANTS:
        for seed in SEEDS:
            run = base / f"{variant}_seed{seed}"
            result, metadata = read_json(run / "result.json"), read_json(run / "metadata.json")
            assert not result["test_loaded"] and result["seed"] == seed and result["variant"] == variant
            assert metadata["config_sha256"] == summary["config_sha256"]
            assert metadata["data_manifest_sha256"] == inputs["manifest"]
            assert metadata["code_sha256"] == summary["code_sha256"]
            path = run / "dev_predictions.jsonl"
            assert sha256(path) == result["dev_predictions_sha256"]
            entries = rows(path)
            mapping = {row["row_id"]: row for row in entries}
            assert len(entries) == len(mapping) == len(gold) and mapping.keys() == gold.keys()
            assert all(row["gold"] == gold[row_id] for row_id, row in mapping.items())
            matrix = [[0] * 3 for _ in range(3)]
            for entry in entries:
                matrix[entry["gold"]][entry["prediction"]] += 1
            assert matrix == result["primary_dev"]["confusion_matrix"]
            predictions[variant, seed], outcomes[variant, seed] = mapping, result
            histories[variant, seed] = read_json(run / "history.json")
            inputs[run.name] = {"result": sha256(run / "result.json"), "predictions": sha256(path)}
    report = {"date": "2026-10-10", "scope": "Development only; repeated predictions on the same 2390 examples are not independent samples",
              "test_loaded": False, "frozen_config_and_code_verified": True,
              "input_sha256": inputs, "models": {}, "paired_errors": [], "coverage": {}}
    for name, view in views.items():
        report["coverage"][name] = {"rows": len(view), "by_main_class": {}}
        for label in range(3):
            selected = [r for r in view if r["main_label"] == label]
            report["coverage"][name]["by_main_class"][label] = {
                "rows": len(selected), "target_annotated": sum(r["target_labels"][0] >= 0 for r in selected),
                "span_annotated_before_alignment": sum(r["span_indices"] is not None for r in selected)}
        if name == "train":
            report["coverage"][name]["native_target_counts"] = {
                target: dict(Counter(r["target_labels"][t] for r in view if r["target_labels"][t] >= 0))
                for t, target in enumerate(TARGETS)}
    for variant in VARIANTS:
        results = [outcomes[variant, seed] for seed in SEEDS]
        matrices = [r["primary_dev"]["confusion_matrix"] for r in results]
        cm = [[sum(m[i][j] for m in matrices) for j in range(3)] for i in range(3)]
        entry = {"macro_f1": mean_sd([r["primary_dev"]["macro_f1"] for r in results]),
            "summed_confusion_matrix_over_three_runs": cm,
            "offensive_missed_to_clean_rate": cm[1][0] / sum(cm[1]),
            "offensive_missed_to_hate_rate": cm[1][2] / sum(cm[1]),
            "hate_missed_to_clean_rate": cm[2][0] / sum(cm[2]),
            "always_offensive_to_clean_rows": sum(label == 1 and all(predictions[variant, seed][row_id]["prediction"] == 0 for seed in SEEDS) for row_id, label in gold.items()),
            "best_epochs": {seed: outcomes[variant, seed]["best_epoch"] for seed in SEEDS},
            "epoch_macro_f1": {seed: [h["primary_dev"]["macro_f1"] for h in histories[variant, seed]] for seed in SEEDS}}
        if variant != "pac":
            entry["native_target_dev"] = {}
            for t, target in enumerate(TARGETS):
                metrics = [r["target_dev"]["per_target"][t] for r in results]
                native = metrics[0]["confusion_matrix"]
                supports = [sum(row) for row in native]
                positive = sum(supports[1:])
                entry["native_target_dev"][target] = {"support_by_state_0_to_3": supports,
                    "mean_four_state_macro_f1": statistics.mean(m["macro_f1"] for m in metrics),
                    "presence_recall_by_seed": {seed: sum(sum(m["confusion_matrix"][i][1:]) for i in range(1, 4)) / positive if positive else None for seed, m in zip(SEEDS, metrics)},
                    "correct_non_normal_by_seed": {seed: sum(m["confusion_matrix"][i][i] for i in range(1, 4)) for seed, m in zip(SEEDS, metrics)}}
            entry["span_positive_token_f1"] = mean_sd([r["span_dev"]["per_class"][1]["f1"] for r in results])
            entry["span_metric_scope"] = "Aligned subword positive-class F1; not native span F1 or proof of faithful explanations"
        report["models"][variant] = entry
    for candidate, control in (("multitask", "pac"), ("target_attention", "pac"), ("target_attention", "multitask")):
        for seed in SEEDS:
            counts = {label: {"fixed": 0, "regressed": 0, "both_wrong": 0, "both_correct": 0} for label in range(3)}
            for row_id, label in gold.items():
                a = predictions[candidate, seed][row_id]["prediction"] == label
                b = predictions[control, seed][row_id]["prediction"] == label
                category = "both_correct" if a and b else "fixed" if a else "regressed" if b else "both_wrong"
                counts[label][category] += 1
            report["paired_errors"].append({"candidate": candidate, "control": control, "seed": seed, "by_gold_label": counts})
    report["shared_failure_rows"] = {
        "offensive_always_predicted_clean_all_nine_runs": sum(label == 1 and all(predictions[v, s][row_id]["prediction"] == 0 for v in VARIANTS for s in SEEDS) for row_id, label in gold.items()),
        "hate_always_predicted_clean_all_nine_runs": sum(label == 2 and all(predictions[v, s][row_id]["prediction"] == 0 for v in VARIANTS for s in SEEDS) for row_id, label in gold.items())}
    destination = ROOT / "audits/research_evidence_20261010.json"
    write_json(destination, report)
    print(json.dumps({"path": str(destination), "models": report["models"], "coverage": report["coverage"],
                      "shared_failures": report["shared_failure_rows"]}, indent=2))


if __name__ == "__main__":
    main()
