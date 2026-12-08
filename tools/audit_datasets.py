from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from audit_common import ROOT, read_csv, read_json, sha256, text_id, text_key, valid_spans, within, write_csv, write_json


def snapshot_id(record: dict) -> str:
    return f"{record['dataset']}/{record['split']}"


def load_snapshots(manifest: dict) -> tuple[list[dict], list[dict]]:
    loaded, reports = [], []
    for record in manifest["snapshots"]:
        name = snapshot_id(record)
        report = {"snapshot": name, "status": record["status"]}
        if record["status"] != "available":
            reports.append(report)
            continue
        path = within(ROOT, ROOT / record["path"])
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Snapshot differs from source manifest: {name}")
        columns, rows = read_csv(path)
        report.update({"rows": len(rows), "columns": columns, "sha256": record["sha256"]})
        if record.get("kind") == "annotation_metadata":
            # Template text is not an instantiated test case. Do not enter it into text overlap groups.
            quality_columns = ("unnatural_count", "context_count", "count_sentiment_nonsensical")
            quality_values = {column: [row[column].strip() for row in rows if row[column].strip()]
                              for column in quality_columns}
            report.update({"text_overlap_excluded": True, "unique_templates": len({row["t_id_full"] for row in rows}),
                "placeholder_rows": sum(bool(re.search(r"\[[^\]]+\]", row["t_case_local"])) for row in rows),
                "quality_flag_rows": {column: sum(float(value) > 0 for value in values)
                                      for column, values in quality_values.items()},
                "quality_flag_missing_rows": {column: len(rows) - len(values)
                                              for column, values in quality_values.items()},
                "majority_counts": dict(Counter(row["sentiment_majority"] for row in rows))})
            loaded.append({"record": record, "rows": rows, "metadata_only": True, "name": name})
            reports.append(report)
            continue
        text_column = record["text_column"]
        label_columns = record.get("label_columns", [record["label_column"]] if record.get("label_column") else [])
        required = [text_column] + label_columns + ([record["span_column"]] if record.get("span_column") else [])
        if not set(required).issubset(columns):
            raise ValueError(f"Missing required columns: {name}: {set(required) - set(columns)}")
        texts = [row[text_column] for row in rows]
        bad_rows = defaultdict(set)
        for index, text in enumerate(texts):
            if not text.strip():
                bad_rows[index].add("empty_text")
        report["empty_text_rows"] = len(bad_rows)
        if label_columns:
            report["native_label_counts"] = {column: dict(sorted(Counter(row[column] for row in rows).items()))
                                              for column in label_columns}
            for index, row in enumerate(rows):
                if any(row[column] not in record["labels"] for column in label_columns):
                    bad_rows[index].add("invalid_native_label")
        if record.get("span_column"):
            span_errors, empty_spans = Counter(), 0
            for index, row in enumerate(rows):
                spans, issue = valid_spans(row[record["span_column"]], texts[index])
                if issue:
                    span_errors[issue] += 1
                    bad_rows[index].add(issue)
                elif not spans:
                    empty_spans += 1
            report.update({"span_errors": dict(span_errors), "empty_span_rows": empty_spans})
        if record["dataset"] == "seahatecheck_gold_all_vi":
            report["expected_label_counts"] = dict(Counter(row["t_gold"] for row in rows))
            report["unique_templates"] = len({row["t_id_full"] for row in rows})
            report["native_adapter_status"] = "Pending annotated-instance join and quality filtering; template gold is not a human verdict for every generated case"
        label_groups = defaultdict(set)
        for index, text in enumerate(texts):
            key = text_key(text, "nfc_lower")
            if key and label_columns:
                label_groups[key].add(tuple(rows[index][column] for column in label_columns))
        conflicts = {key for key, labels in label_groups.items() if len(labels) > 1}
        report["within_split_native_label_conflict_groups"] = len(conflicts)
        report["within_split_native_label_conflict_rows"] = sum(text_key(text, "nfc_lower") in conflicts for text in texts)
        for index, text in enumerate(texts):
            if text_key(text, "nfc_lower") in conflicts:
                bad_rows[index].add("native_label_conflict_review")
        report["issue_rows"] = len(bad_rows)
        report["duplicates"] = {}
        for profile in ("raw", "whitespace", "nfc_lower"):
            counts = Counter(text_key(text, profile) for text in texts if text_key(text, profile))
            report["duplicates"][profile] = {"unique_nonempty_texts": len(counts),
                "duplicate_groups": sum(value > 1 for value in counts.values()),
                "redundant_rows": sum(value - 1 for value in counts.values())}
        loaded.append({"record": record, "name": name, "rows": rows, "texts": texts,
                       "bad_rows": bad_rows, "metadata_only": False})
        reports.append(report)
        print(f"Schema audited: {name} ({len(rows)} rows)", flush=True)
    return loaded, reports


def overlap_matrix(snapshots: list[dict], profile: str) -> list[dict]:
    entries = []
    counters = {item["name"]: Counter(text_key(text, profile) for text in item["texts"]
                                    if text_key(text, profile)) for item in snapshots if not item["metadata_only"]}
    for left, right in itertools.combinations(sorted(counters), 2):
        common = counters[left].keys() & counters[right].keys()
        entries.append({"profile": profile, "left": left, "right": right, "shared_unique_texts": len(common),
                        "left_overlapping_rows": sum(counters[left][key] for key in common),
                        "right_overlapping_rows": sum(counters[right][key] for key in common)})
    return entries


def protection_proposal(snapshots: list[dict], protected_splits: list[str]) -> tuple[list[dict], list[dict], list[dict]]:
    groups = defaultdict(list)
    for item in snapshots:
        if item["metadata_only"]:
            continue
        for index, text in enumerate(item["texts"]):
            key = text_key(text, "nfc_lower")
            if key:
                groups[key].append((item["name"], item["record"]["split"], index))
    exclusions, summaries, memberships = [], [], []
    for key, members in sorted(groups.items()):
        if len(members) > 1:
            for name, split, index in members:
                memberships.append({"text_group_sha256": text_id(key), "snapshot": name, "row_index": index})
    for item in snapshots:
        if item["metadata_only"] or item["record"]["split"] not in ("train", "dev"):
            continue
        reasons_count = Counter()
        excluded_count = 0
        seen = set()
        for index, text in enumerate(item["texts"]):
            key = text_key(text, "nfc_lower")
            reasons = set(item["bad_rows"].get(index, set()))
            others = groups.get(key, [])
            if item["record"]["split"] == "train":
                if any(split in protected_splits for _, split, _ in others):
                    reasons.add("matches_protected_dev_or_test_text")
                if key and key in seen:
                    reasons.add("within_training_duplicate")
            elif any(split in ("test", "functional_test") for _, split, _ in others):
                reasons.add("dev_matches_test_text")
            seen.add(key)
            if reasons:
                excluded_count += 1
                reasons_count.update(reasons)
                exclusions.append({"snapshot": item["name"], "row_index": index,
                                   "text_group_sha256": text_id(key), "reasons": ";".join(sorted(reasons))})
        summaries.append({"snapshot": item["name"], "total_rows": len(item["texts"]),
                          "proposed_excluded_rows": excluded_count,
                          "proposed_remaining_rows": len(item["texts"]) - excluded_count,
                          "reason_counts_nonexclusive": dict(reasons_count)})
    return exclusions, summaries, memberships


def legacy_preprocessed_overlap(snapshots: list[dict]) -> dict:
    data = {item["record"]["split"]: [text_key(row["preprocessed_text"], "whitespace") for row in item["rows"]]
            for item in snapshots if item["record"]["dataset"] == "vihsd_legacy"}
    train, dev, test = (set(data[split]) - {""} for split in ("train", "dev", "test"))
    mask_count = sum(bool(key) and key in train | dev for key in data["test"])
    return {"profile": "legacy_preprocessed_text_whitespace_not_lowercase", "train_dev_shared_unique": len(train & dev),
            "train_test_shared_unique": len(train & test), "dev_test_shared_unique": len(dev & test),
            "test_rows_matching_train_or_dev": mask_count, "test_rows_no_overlap": len(data["test"]) - mask_count,
            "agrees_with_historical_978_row_diagnostic": mask_count == 978}


def article_overlap(snapshots: list[dict]) -> list[dict]:
    entries = []
    titles = {item["record"]["split"]: Counter(text_key(row["Title"], "nfc_lower") for row in item["rows"]
              if row["Title"].strip()) for item in snapshots if item["record"]["dataset"] == "victsd"}
    for left, right in itertools.combinations(sorted(titles), 2):
        common = titles[left].keys() & titles[right].keys()
        entries.append({"left": left, "right": right, "shared_title_groups": len(common),
                        "left_rows": sum(titles[left][key] for key in common),
                        "right_rows": sum(titles[right][key] for key in common),
                        "interpretation": "Title proxy for article provenance; distinct from identical-comment overlap"})
    return entries


def shingles(text: str, size: int) -> set[str]:
    return {text[start:start + size] for start in range(max(1, len(text) - size + 1))}


def jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left or right else 1.0


def near_duplicate_audit(snapshots: list[dict], policy: dict) -> tuple[list[dict], dict]:
    from datasketch import MinHash, MinHashLSH

    grouped = defaultdict(set)
    for item in snapshots:
        if not item["metadata_only"]:
            for text in item["texts"]:
                key = text_key(text, policy["profile"])
                if len(key) >= policy["min_characters"]:
                    grouped[key].add(item["name"])
    # Order uses text hashes rather than labels or predictions. Equal texts were handled in the exact audit.
    ordered = sorted(grouped, key=text_id)
    index = MinHashLSH(threshold=policy["lsh_threshold"], num_perm=policy["permutations"])
    accepted, comparisons = [], 0
    shingle_sets = {}
    complete = True
    for position, key in enumerate(ordered):
        key_id = text_id(key)
        values = shingles(key, policy["character_shingle_size"])
        sketch = MinHash(num_perm=policy["permutations"], seed=policy["seed"])
        sketch.update_batch([value.encode("utf-8") for value in sorted(values)])
        for candidate in sorted(index.query(sketch)):
            if comparisons >= policy["max_candidate_comparisons"]:
                complete = False
                break
            comparisons += 1
            score = jaccard(values, shingle_sets[candidate])
            if score >= policy["verified_jaccard_threshold"]:
                accepted.append({"left_group_sha256": candidate, "right_group_sha256": key_id,
                                 "jaccard": round(score, 8)})
        if not complete:
            break
        index.insert(key_id, sketch)
        shingle_sets[key_id] = values
        if position % 5000 == 0:
            print(f"Near-duplicate scan: {position}/{len(ordered)} unique texts", flush=True)
    summaries = Counter()
    id_snapshots = {text_id(key): names for key, names in grouped.items()}
    for pair in accepted:
        combinations = {tuple(sorted((left, right))) for left in id_snapshots[pair["left_group_sha256"]]
                        for right in id_snapshots[pair["right_group_sha256"]]}
        for left, right in combinations:
            summaries[f"{left} <> {right}"] += 1
    return accepted, {"policy": policy, "eligible_unique_texts": len(ordered), "processed_unique_texts": len(shingle_sets),
        "candidate_comparisons": comparisons, "verified_pairs": len(accepted), "candidate_scan_complete": complete,
        "coverage": "Approximate LSH candidates only; high Jaccard can still miss meaningful negation changes",
        "pair_counts_by_snapshot": dict(sorted(summaries.items())), "automatic_exclusions_applied": False}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit isolated snapshots; never train, relabel, or rewrite datasets")
    parser.add_argument("--skip-near", action="store_true", help="Schema/exact-only diagnostic; marks near audit incomplete")
    args = parser.parse_args()
    manifest = read_json(ROOT / "audits/source_manifest.json")
    policy_path = ROOT / "configs/audit_policy.json"
    policy = read_json(policy_path)
    loaded, schemas = load_snapshots(manifest)
    overlaps = [entry for profile in policy["exact_profiles"] for entry in overlap_matrix(loaded, profile)]
    exclusions, proposals, groups = protection_proposal(loaded, policy["protected_splits"])
    near_pairs, near_summary = ([], {"status": "skipped", "candidate_scan_complete": False}) if args.skip_near else near_duplicate_audit(loaded, policy["near_duplicate"])
    write_csv(ROOT / "audits/exact_overlap.csv", overlaps, ["profile", "left", "right", "shared_unique_texts", "left_overlapping_rows", "right_overlapping_rows"])
    write_csv(ROOT / "audits/exact_group_memberships.csv", groups, ["text_group_sha256", "snapshot", "row_index"])
    write_csv(ROOT / "audits/proposed_exclusions.csv", exclusions, ["snapshot", "row_index", "text_group_sha256", "reasons"])
    write_csv(ROOT / "audits/near_duplicate_candidates.csv", near_pairs, ["left_group_sha256", "right_group_sha256", "jaccard"])
    summary = {"local_date": manifest["local_date"], "source_manifest_sha256": sha256(ROOT / "audits/source_manifest.json"),
        "policy_sha256": sha256(policy_path), "schemas": schemas, "legacy_overlap": legacy_preprocessed_overlap(loaded),
        "proposed_protection": proposals, "victsd_article_title_overlap": article_overlap(loaded), "near_duplicate": near_summary,
        "test_texts_exported": False, "individual_test_labels_exported": False, "test_inference_run": False,
        "training_approved": False, "raw_files_modified": False,
        "outstanding": ["Finalize native metrics and fair supervision controls", "Review license/access conditions before redistribution",
            "Resolve near-duplicate group policy and ViCTSD article groups before training", "Validate SEAHateCheck instantiated annotation join and quality filters"]}
    write_json(ROOT / "audits/dataset_audit.json", summary)
    print(json.dumps({"snapshots_audited": len(loaded), "legacy_overlap": summary["legacy_overlap"],
                      "near_pairs": near_summary.get("verified_pairs"), "training_approved": False}, indent=2), flush=True)


if __name__ == "__main__":
    main()
