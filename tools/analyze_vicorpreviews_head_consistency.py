"""Posthoc native dev classifier/span agreement; no inference or semantic tagging."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json, sha256, write_json
from tools.evaluate_native_aux_dev import character_f1

DIRECTORY = ROOT / "audits/vicorpreviews_native_analysis_v1"


def head_consistency(span_rows, primary_rows):
    primary = {r["row_id"]: r for r in primary_rows}
    if len(primary) != len(primary_rows) or set(primary) != {r["row_id"] for r in span_rows}:
        raise ValueError("Primary/span IDs differ or repeat")
    counts = {"known_empty_supported": 0, "known_empty_main_clean_span_positive": 0,
              "known_empty_main_harmful_span_positive": 0, "known_empty_main_harmful_span_empty": 0,
              "known_positive_supported": 0, "known_positive_main_clean_span_positive": 0,
              "known_positive_main_harmful_span_empty": 0}
    conditional = {str(gold): {str(pred): [] for pred in range(3)} for gold in (1, 2)}
    for row in span_rows:
        p = primary[row["row_id"]]
        if row["split"] != "dev" or p["gold"] != row["native_main_gold"] or p["group_id"] != row["group_id"]:
            raise ValueError("Primary/span native gold/group differs")
        if not row["gold_available"] or row["predicted_raw_indices"] is None:
            continue
        positive = bool(row["predicted_raw_indices"])
        if not row["gold_raw_indices"]:
            counts["known_empty_supported"] += 1
            if p["prediction"] == 0 and positive:
                counts["known_empty_main_clean_span_positive"] += 1
            if p["prediction"] != 0:
                counts["known_empty_main_harmful_span_positive" if positive else "known_empty_main_harmful_span_empty"] += 1
        else:
            counts["known_positive_supported"] += 1
            if p["prediction"] == 0 and positive:
                counts["known_positive_main_clean_span_positive"] += 1
            if p["prediction"] != 0 and not positive:
                counts["known_positive_main_harmful_span_empty"] += 1
            if str(p["gold"]) in conditional:
                conditional[str(p["gold"])][str(p["prediction"])].append(character_f1(row["gold_raw_indices"], row["predicted_raw_indices"]))
    return {"counts": counts, "positive_span_f1_by_gold_and_main_prediction": {
        gold: {pred: {"rows": len(scores), "mean": statistics.mean(scores) if scores else None}
               for pred, scores in values.items()} for gold, values in conditional.items()},
        "scope": "Conditional descriptive cohorts; neither causal explanation nor faithfulness proof"}


def main():
    analysis_path = DIRECTORY / "analysis.json"
    analysis = read_json(analysis_path)
    if not analysis["all_six_primary_and_span_metrics_reproduced"] or analysis["test_loaded"]:
        raise ValueError("Verified complete native dev analysis required")
    hashes = {str(analysis_path): sha256(analysis_path)}
    runs = []
    for arm in ("m0", "ms"):
        for seed in (42, 2024, 3407):
            folder = ROOT / "experiments/vicorpreviews_native_v1" / arm / f"multitask_seed{seed}"
            records = []
            for filename in ("span_dev_predictions.jsonl", "dev_predictions.jsonl"):
                path = folder / filename
                digest = sha256(path)
                if analysis["provenance"]["input_sha256"][str(path)] != digest:
                    raise ValueError("Verified export changed")
                hashes[str(path)] = digest
                records.append([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()])
            runs.append({"arm": arm, "seed": seed, **head_consistency(*records)})
    summary = {}
    for arm in ("m0", "ms"):
        subset = [r for r in runs if r["arm"] == arm]
        summary[arm] = {key: {"mean": statistics.mean(r["counts"][key] for r in subset),
                             "sample_sd": statistics.stdev(r["counts"][key] for r in subset)}
                        for key in subset[0]["counts"]}
    write_json(DIRECTORY / "head_consistency.json", {"runs": runs, "summary": summary, "input_sha256": hashes,
               "script_sha256": sha256(Path(__file__)), "test_loaded": False, "inference_performed": False,
               "scope": "Posthoc classifier/span agreement on native dev; no semantic causes inferred"})
    print(json.dumps({"ms_mean_counts": summary["ms"]}, indent=2))


if __name__ == "__main__":
    main()
