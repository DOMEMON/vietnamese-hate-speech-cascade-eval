"""Create blinded, deliberately sampled development review sheets; no test access."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json, sha256, write_csv, write_json
from src.train import read_views
from src.train_full import code_hashes

VARIANTS = ("pac", "multitask", "target_attention")
SEEDS = (42, 2024, 3407)


def select_cases(rows, predictions):
    pools = {"persistent_harmful_to_clean": [], "all_correct_control": [], "mixed_outcomes_control": []}
    for row in rows:
        gold = row["main_label"]
        labels = [mapping[row["row_id"]]["prediction"] for mapping in predictions.values()]
        if gold != 0 and all(label == 0 for label in labels):
            pools["persistent_harmful_to_clean"].append(row)
        elif all(label == gold for label in labels):
            pools["all_correct_control"].append(row)
        elif any(label == gold for label in labels) and any(label != gold for label in labels):
            pools["mixed_outcomes_control"].append(row)
    selected = [("persistent_harmful_to_clean", row) for row in pools["persistent_harmful_to_clean"]]
    for category in ("all_correct_control", "mixed_outcomes_control"):
        for label in range(3):
            pool = [row for row in pools[category] if row["main_label"] == label]
            ranked = sorted(pool, key=lambda row: hashlib.sha256(f"review-v1-1709:{row['row_id']}".encode()).hexdigest())
            selected.extend((category, row) for row in ranked[:10])
    return sorted(selected, key=lambda pair: hashlib.sha256(f"blind-order-1709:{pair[1]['row_id']}".encode()).hexdigest())


def main():
    config_path = ROOT / "configs/full_dev_v1.json"
    config = read_json(config_path)
    base = ROOT / "experiments/full_dev_v1"
    suite = read_json(base / "suite_summary.json")
    if suite["test_loaded"] or suite["smoke_only"] or suite["config_sha256"] != sha256(config_path):
        raise ValueError("Historical suite identity mismatch")
    if suite["code_sha256"] != code_hashes():
        raise ValueError("Historical trainer changed")
    views, _, data_hash = read_views(config)
    if data_hash != suite["data_manifest_sha256"]:
        raise ValueError("Data manifest changed")
    rows = views["dev"]
    gold = {row["row_id"]: row["main_label"] for row in rows}
    predictions, hashes = {}, {}
    for variant in VARIANTS:
        for seed in SEEDS:
            folder = base / f"{variant}_seed{seed}"
            result = read_json(folder / "result.json")
            path = folder / "dev_predictions.jsonl"
            digest = sha256(path)
            if digest != result["dev_predictions_sha256"] or result["test_loaded"]:
                raise ValueError("Historical predictions changed")
            entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
            mapping = {entry["row_id"]: entry for entry in entries}
            if (len(entries) != len(mapping) or mapping.keys() != gold.keys()
                    or any(entry["gold"] != gold[key] for key, entry in mapping.items())):
                raise ValueError("Prediction/gold alignment mismatch")
            predictions[f"{variant}_seed{seed}"] = mapping
            hashes[str(path.relative_to(ROOT))] = digest
    selected = select_cases(rows, predictions)
    destination = ROOT / "audits/dev_error_review_v1"
    columns = ["case_id", "raw_text", "reviewed_class", "truncation", "slang_teencode", "missing_diacritics",
               "unclear_target", "negation_quotation", "missing_context", "label_ambiguity", "other",
               "notes", "reviewer", "review_date"]
    blinded, private = [], []
    for index, (category, row) in enumerate(selected, 1):
        case_id = f"DEV-{index:03d}"
        entry = dict.fromkeys(columns, "")
        entry.update(case_id=case_id, raw_text=row["text"])
        blinded.append(entry)
        private.append({"case_id": case_id, "row_id": row["row_id"], "group_id": row["group_id"],
                        "selection_stratum": category, "original_gold": row["main_label"],
                        "predictions": {name: mapping[row["row_id"]]["prediction"] for name, mapping in predictions.items()}})
    for name in ("reviewer_a.csv", "reviewer_b.csv"):
        path = destination / name
        if path.exists():
            raise ValueError("Review sheet already exists; refusing to overwrite human work")
        write_csv(path, blinded, columns)
    write_json(destination / "PRIVATE_selection_and_predictions.json", private)
    write_json(destination / "manifest.json", {
        "cases": len(selected), "selection_counts": dict(Counter(category for category, _ in selected)),
        "persistent_failures_by_gold": dict(Counter(row["main_label"] for category, row in selected
                                                    if category == "persistent_harmful_to_clean")),
        "test_loaded": False, "human_annotations_completed": False, "sampling_seed": 1709,
        "data_manifest_sha256": data_hash, "historical_prediction_sha256": hashes,
        "limitations": "Purposive development sample, not prevalence estimation or independent evaluation",
        "review_files_sha256": {name: sha256(destination / name) for name in ("reviewer_a.csv", "reviewer_b.csv")}})
    print(json.dumps({"path": str(destination), "cases": len(selected), "human_annotations_completed": False}, indent=2))


if __name__ == "__main__":
    main()
