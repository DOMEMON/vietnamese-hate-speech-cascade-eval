"""Post-hoc dev error transitions and private blinded review, never test inference."""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vicorpreviews_data import read_native_views
from tools.analyze_aux_ablation import align_predictions, metrics
from tools.analyze_content_controls import verify_score
from tools.analyze_vicorpreviews_native import span_details, validate_span_rows
from tools.audit_common import ROOT, read_json, sha256, write_csv, write_json
from tools.evaluate_native_aux_dev import character_f1
from tools.run_native_span_weight import verify_hashes

SEEDS = (42, 2024, 3407)
OUT = ROOT / "audits/native_span_weight_analysis_v1"


def transition(gold, old, new):
    if old == gold and new == gold:
        return "both_correct"
    if old != gold and new == gold:
        return "rescued"
    if old == gold and new != gold:
        return "regressed"
    return "both_wrong"


def panel_indices(rows, statuses, limit=120):
    """Round-robin error categories/classes with one row per existing text group."""
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        values = statuses[i]
        if "rescued" in values and "regressed" in values:
            kind = "mixed_direction"
        elif "rescued" in values:
            kind = "some_rescue_no_regression"
        elif "regressed" in values:
            kind = "some_regression_no_rescue"
        elif all(v == "both_correct" for v in values):
            kind = "all_correct_control"
        else:
            kind = "persistent_or_seed_variable_error"
        key = (kind, row["main_label"])
        rank = hashlib.sha256(("span-weight-review-v1:" + row["row_id"]).encode()).hexdigest()
        buckets[key].append((rank, i))
    for values in buckets.values():
        values.sort(reverse=True)
    selected, used = [], set()
    while len(selected) < limit:
        added = False
        for key in sorted(buckets):
            while buckets[key]:
                _, i = buckets[key].pop()
                group = rows[i]["group_id"]
                if group not in used:
                    used.add(group)
                    selected.append((i, key))
                    added = True
                    break
            if len(selected) == limit:
                break
        if not added:
            break
    return sorted(selected, key=lambda item: hashlib.sha256(("blind-order:" + rows[item[0]]["row_id"]).encode()).hexdigest())


def main():
    stage = ROOT / "experiments/native_span_weight_v1"
    lock = read_json(stage / "suite_lock.json")
    suite = read_json(stage / "suite_summary.json")
    if not suite["complete"] or suite["test_loaded"] or suite["completed_new_runs"] != 3:
        raise ValueError("Require completed three-seed intervention")
    verify_hashes(lock["input_sha256"])
    hashes = dict(lock["input_sha256"])

    def track(path, expected=None):
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Changed artifact: {path}")
        hashes[str(path)] = digest
        return path

    for p in (stage / "suite_lock.json", stage / "suite_summary.json", Path(__file__),
              ROOT / "tools/analyze_vicorpreviews_native.py", ROOT / "tools/evaluate_native_aux_dev.py"):
        track(p)
    config = read_json(ROOT / "experiments/vicorpreviews_native_v1/resolved_configs/m0.json")
    views, fingerprints, manifest = read_native_views(config)
    if fingerprints != lock["expected"]["subset_fingerprints"] or manifest != lock["expected"]["data_manifest_sha256"]:
        raise ValueError("Frozen native cohort mismatch")
    rows = views["dev"]
    gold = [r["main_label"] for r in rows]
    predictions, spans, scores, per_seed = {}, {}, {}, {}
    reference_projection = None
    for seed in SEEDS:
        for arm in ("w10", "w1"):
            folder = (ROOT / "experiments/vicorpreviews_native_v1/ms" if arm == "w10" else stage / "ms_w1") / f"multitask_seed{seed}"
            result = read_json(track(folder / "result.json"))
            if result["test_loaded"] or result["smoke_only"] or result["seed"] != seed:
                raise ValueError("Unexpected result identity")
            track(folder / "best_model.pt", result["selected_model_sha256"])
            path = track(folder / "dev_predictions.jsonl", result["dev_predictions_sha256"])
            entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            values = align_predictions(entries, rows)
            score = metrics(gold, values)
            verify_score(score, result["primary_dev"])
            path = track(folder / "span_dev_predictions.jsonl", result["native_span_dev"]["prediction_sha256"])
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            validate_span_rows(records, rows)
            projection = [{k: v for k, v in r.items() if k not in ("predicted_active_subword_labels", "predicted_raw_indices")} for r in records]
            if reference_projection is not None and projection != reference_projection:
                raise ValueError("Span projection differs between runs")
            reference_projection = projection
            predictions[arm, seed], spans[arm, seed], scores[arm, seed] = values, records, score
        status = [transition(g, a, b) for g, a, b in zip(gold, predictions["w10", seed], predictions["w1", seed])]
        by_transition = {}
        for kind in ("rescued", "regressed", "both_correct", "both_wrong"):
            indices = [i for i, value in enumerate(status) if value == kind]
            deltas = []
            for i in indices:
                a, b = spans["w10", seed][i], spans["w1", seed][i]
                if a["gold_available"] and a["gold_raw_indices"] and a["predicted_raw_indices"] is not None:
                    deltas.append(character_f1(b["gold_raw_indices"], b["predicted_raw_indices"]) - character_f1(a["gold_raw_indices"], a["predicted_raw_indices"]))
            by_transition[kind] = {"rows": len(indices), "positive_supported_rows": len(deltas),
                                   "mean_positive_span_f1_delta": statistics.mean(deltas) if deltas else None}
        per_seed[str(seed)] = {"classification_transitions": dict(Counter(status)),
            "by_gold_class": {str(label): dict(Counter(status[i] for i, g in enumerate(gold) if g == label)) for label in range(3)},
            "confusion_delta_w1_minus_w10": (np.asarray(scores["w1", seed]["confusion_matrix"]) - np.asarray(scores["w10", seed]["confusion_matrix"])).tolist(),
            "span_by_classification_transition": by_transition,
            "span_details": {arm: span_details(spans[arm, seed]) for arm in ("w10", "w1")}}
    statuses = [[transition(gold[i], predictions["w10", s][i], predictions["w1", s][i]) for s in SEEDS] for i in range(len(rows))]
    panel = panel_indices(rows, statuses)
    blind, key = [], []
    for number, (i, stratum) in enumerate(panel, 1):
        case_id = f"VCW-{number:03d}"
        blind.append({"case_id": case_id, "text": rows[i]["text"], "reviewer": "", "proposed_label_or_uncertain": "",
                      "target_and_context_notes": "", "evidence_text": "", "ambiguity_notes": ""})
        key.append({"case_id": case_id, "row_id": rows[i]["row_id"], "group_id": rows[i]["group_id"],
                    "gold": gold[i], "stratum": stratum[0], "statuses_by_seed": dict(zip(map(str, SEEDS), statuses[i])),
                    "predictions": {arm: {str(s): int(predictions[arm, s][i]) for s in SEEDS} for arm in ("w10", "w1")}})
    OUT.mkdir(parents=True, exist_ok=True)
    # Filled human review files must never be overwritten by an analysis rerun.
    for name in ("reviewer_a.csv", "reviewer_b.csv"):
        path = OUT / name
        if not path.exists():
            write_csv(path, blind, list(blind[0]))
    write_json(OUT / "private_review_key.json", key)
    report = {"test_loaded": False, "dev_rows": len(rows), "seeds": list(SEEDS), "per_seed": per_seed,
              "input_sha256": hashes, "panel_rows": len(panel), "human_review_completed": False,
              "panel_sampling": "Post-hoc deterministic class/transition strata; one row per group, not prevalence estimation",
              "interpretation": "Descriptive association only; span head is not classifier input; no causal explanation or significance claim"}
    write_json(OUT / "analysis.json", report)
    lines = ["# Native span-weight error analysis", "", "Private dev-only analysis; no test inference. Human review remains pending.", "",
             "| Seed | Wrong -> correct | Correct -> wrong | Both correct | Both wrong |",
             "|---|---:|---:|---:|---:|"]
    for seed, data in per_seed.items():
        counts = data["classification_transitions"]
        lines.append(f"| {seed} | " + " | ".join(str(counts.get(k, 0)) for k in ("rescued", "regressed", "both_correct", "both_wrong")) + " |")
    lines += ["", "Direction is weight10 -> weight1. Class-specific transition and span details: analysis.json.",
              "Do not interpret overlap between span and classification changes as causal evidence.", "",
              f"Review panel: {len(panel)} unique groups. Both reviewers receive the same blinded cases for independent review.",
              "Fill reviewer, tentative label (or uncertain), target/context, evidence, and ambiguity notes.",
              "Keep private_review_key.json hidden until independent review is complete. Do not replace original gold labels.",
              "Sampling is deliberately enriched for changes/errors; panel proportions are not population error rates.",
              "Restricted dataset: keep raw examples and the review files local; do not publish or redistribute.",
              "Current decision: close this one-factor intervention without promoting weight1; run fixed-budget baselines next."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "panel_rows": len(panel), "transitions": {s: d["classification_transitions"] for s, d in per_seed.items()}}))


if __name__ == "__main__":
    main()
