"""Recompute frozen dev predictions and separate positive evidence from empty spans."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.evaluate_native_aux_dev import ARMS, SEEDS, character_f1, span_metrics, target_metrics

DESTINATION = ROOT / "audits/native_aux_dev_v1"


def span_subgroups(records):
    supported = [r for r in records if r["predicted_raw_indices"] is not None]
    positive = [r for r in supported if r["gold_raw_indices"]]
    negative = [r for r in supported if not r["gold_raw_indices"]]
    detected = sum(bool(r["predicted_raw_indices"]) for r in positive)
    false_positive = sum(bool(r["predicted_raw_indices"]) for r in negative)
    values = [character_f1(r["gold_raw_indices"], r["predicted_raw_indices"]) for r in positive]
    return {
        "all_rows": len(records), "supported_rows": len(supported),
        "unsupported_rows": len(records) - len(supported),
        "positive_gold_rows": len(positive), "empty_gold_rows": len(negative),
        "positive_gold_mean_character_f1": statistics.mean(values) if values else None,
        "positive_gold_any_prediction_recall": detected / len(positive) if positive else None,
        "empty_gold_false_positive_rate": false_positive / len(negative) if negative else None,
        "positive_gold_empty_predictions": len(positive) - detected,
        "empty_gold_nonempty_predictions": false_positive,
        "empty_prediction_baseline_both_empty_1": len(negative) / len(supported) if supported else None,
        "empty_prediction_baseline_both_empty_0": 0.0 if supported else None,
    }


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main():
    summary = read_json(DESTINATION / "summary.json")
    if not summary["complete_nine_runs"] or summary["test_loaded"]:
        raise ValueError("Require all nine dev-only exports")
    sources, results, reference = {}, [], {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = DESTINATION / arm / f"seed{seed}"
            metadata = read_json(folder / "metrics.json")
            if metadata["test_loaded"] or metadata["training_performed"]:
                raise ValueError("Expected inference-only development artifacts")
            rows = {}
            for name in ("targets_dev", "spans_dev"):
                path = folder / f"{name}_predictions.jsonl"
                digest = sha256(path)
                if digest != metadata["prediction_sha256"][name]:
                    raise ValueError("Export hash changed")
                sources[str(path.relative_to(ROOT))] = digest
                rows[name] = read_rows(path)
                gold_key = "gold_states" if name == "targets_dev" else "gold_raw_indices"
                identity = [(r["row_id"], r["group_id"], r[gold_key]) for r in rows[name]]
                if any(r["split"] != "dev" for r in rows[name]) or len({r[0] for r in identity}) != len(identity):
                    raise ValueError("Non-dev or duplicate prediction IDs")
                if reference.setdefault(name, identity) != identity:
                    raise ValueError("Dev order/gold changed across checkpoints")
            gold = [r["gold_states"] for r in rows["targets_dev"]]
            predicted = [r["predicted_states"] for r in rows["targets_dev"]]
            recalculated = {
                "target_detection": target_metrics(gold, predicted),
                "target_with_level": target_metrics(gold, predicted, True),
                "span_characters": span_metrics(rows["spans_dev"]),
            }
            if any(metadata[name] != value for name, value in recalculated.items()):
                raise ValueError("Stored metric differs from exported predictions")
            sources[str((folder / "metrics.json").relative_to(ROOT))] = sha256(folder / "metrics.json")
            results.append({"arm": arm, "seed": seed, "span_head_supervised": metadata["span_head_supervised"],
                            "span_subgroups": span_subgroups(rows["spans_dev"])})
    aggregates = []
    for arm in ARMS:
        runs = [r for r in results if r["arm"] == arm]
        metrics = {}
        for key in runs[0]["span_subgroups"]:
            values = {str(r["seed"]): r["span_subgroups"][key] for r in runs}
            valid = all(v is not None for v in values.values())
            metrics[key] = {"by_seed": values, "mean": statistics.mean(values.values()) if valid else None,
                            "sample_sd": statistics.stdev(values.values()) if valid else None}
        aggregates.append({"arm": arm, "span_head_supervised": runs[0]["span_head_supervised"], "metrics": metrics})
    write_json(DESTINATION / "subgroup_analysis.json", {
        "source_sha256": sources, "analyzer_sha256": sha256(Path(__file__)),
        "runs": results, "summary": aggregates, "all_nine_export_metrics_reproduced": True,
        "test_loaded": False, "raw_text_exported": False,
        "scope": "Posthoc dev diagnostics on supported raw-character projections; not official benchmark equivalence",
        "caveat": "Any-positive prediction recall is not localization accuracy or explanation faithfulness",
    })
    print(json.dumps({"verified_runs": len(results), "summary": aggregates}, indent=2))


if __name__ == "__main__":
    main()
