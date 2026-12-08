"""CPU-only receipt audit in isolated output paths; never trains or evaluates test."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, clone_file, read_csv, read_json, sha256, text_id, text_key, within, write_csv, write_json
from tools.audit_datasets import near_duplicate_audit


def occurrences(text, span):
    result, offset = [], 0
    while span:
        position = text.find(span, offset)
        if position < 0:
            break
        result.append((position, position + len(span)))
        offset = position + 1
    return result


def span_diagnostic(text, value):
    try:
        spans = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {"status": "invalid_json", "safe_unique_projection": False}
    if not isinstance(spans, list) or any(not isinstance(s, str) or not s.strip() for s in spans):
        return {"status": "not_nonempty_string_list", "safe_unique_projection": False}
    matches = [occurrences(text, span) for span in spans]
    unmatched = [span for span, positions in zip(spans, matches) if not positions]
    nfc_recoverable = sum(bool(occurrences(unicodedata.normalize("NFC", text), unicodedata.normalize("NFC", span)))
                          for span in unmatched)
    repeated = sum(len(positions) > 1 for positions in matches)
    duplicate_entries = len(spans) - len(set(spans))
    safe = not unmatched and not repeated and not duplicate_entries
    intervals = sorted({positions[0] for positions in matches if len(positions) == 1}) if safe else []
    return {"status": "valid", "span_entries": len(spans), "empty": not spans,
            "unmatched_entries": len(unmatched), "nfc_only_recoverable_entries": nfc_recoverable,
            "repeated_occurrence_entries": repeated, "duplicate_entries": duplicate_entries,
            "safe_unique_projection": safe, "unique_intervals": intervals}


def length_summary(values):
    return {"min": int(min(values)), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)), "max": int(max(values))} if values else {}


def text_duplicates(texts, profile):
    counts = Counter(text_key(text, profile) for text in texts if text_key(text, profile))
    return {"unique_nonempty": len(counts), "duplicate_groups": sum(v > 1 for v in counts.values()),
            "redundant_rows": sum(v - 1 for v in counts.values())}


def schema_report(split, columns, rows, config):
    required = {"review", "category", "toxic_spans", "reviewer_id", "company_name", "is_review"}
    if not required.issubset(columns):
        raise ValueError(f"Missing required columns in {split}: {required - set(columns)}")
    texts = [r[config["text_column"]] for r in rows]
    result = {"rows": len(rows), "columns": columns, "empty_review_rows": sum(not t.strip() for t in texts),
              "replacement_character_rows": sum("\ufffd" in t for t in texts),
              "duplicates": {p: text_duplicates(texts, p) for p in ("raw", "whitespace", "nfc_lower")},
              "unique_company_names": len({text_key(r["company_name"], "nfc_lower") for r in rows if r["company_name"].strip()}),
              "unique_nonempty_reviewer_ids": len({r["reviewer_id"] for r in rows if r["reviewer_id"]}),
              "reviewer_id_semantics": "Unconfirmed: repeated identifier is not automatically a shared human reviewer"}
    if split == "test":
        result.update(labels_used=False, span_annotations_used=False,
                      scope="Structural/grouping audit only; no test class distribution, examples or tokenizer statistics")
        return result, []
    labels = Counter(r[config["label_column"]] for r in rows)
    groups = defaultdict(set)
    spans_by_label = defaultdict(Counter)
    span_counts, issues = Counter(), []
    for index, row in enumerate(rows):
        label = row[config["label_column"]]
        groups[text_key(row[config["text_column"]], "nfc_lower")].add(label)
        diag = span_diagnostic(row[config["text_column"]], row[config["span_column"]])
        span_counts[diag["status"]] += 1
        reasons = []
        if diag["status"] != "valid":
            reasons.append(diag["status"])
        else:
            span_counts["span_entries"] += diag["span_entries"]
            span_counts["empty_span_rows"] += diag["empty"]
            span_counts["nonempty_span_rows"] += not diag["empty"]
            spans_by_label[label]["empty" if diag["empty"] else "nonempty"] += 1
            span_counts["safe_unique_projection_rows"] += diag["safe_unique_projection"]
            span_counts["nonempty_safe_unique_projection_rows"] += diag["safe_unique_projection"] and not diag["empty"]
            for key in ("unmatched_entries", "nfc_only_recoverable_entries", "repeated_occurrence_entries", "duplicate_entries"):
                span_counts[key] += diag[key]
                span_counts[key + "_rows"] += diag[key] > 0
                if diag[key]:
                    reasons.append(key)
        if label not in config["expected_labels"]:
            reasons.append("unexpected_label")
        if reasons:
            issues.append({"split": split, "row_index": index,
                           "text_sha256": text_id(row[config["text_column"]]), "reasons": ";".join(reasons)})
    conflicts = {key for key, values in groups.items() if len(values) > 1 and key}
    size_dates = sum(bool(re.match(r"^\d{1,2}/\d{1,2}/\d{4}\b", row["company_size"])) for row in rows)
    result.update(label_counts=dict(labels), label_percentages={k: round(v / len(rows) * 100, 3) for k, v in labels.items()},
                  imbalance_largest_to_smallest=max(labels.values()) / min(labels.values()),
                  invalid_label_rows=sum(v for k, v in labels.items() if k not in config["expected_labels"]),
                  character_length=length_summary([len(t) for t in texts]),
                  whitespace_word_length=length_summary([len(t.split()) for t in texts]),
                  is_review_counts=dict(Counter(r["is_review"] for r in rows)),
                  metadata_missing_rows={name: sum(not r[name].strip() for r in rows)
                                         for name in ("company_name", "reviewer_id", "company_size", "company_address")},
                  company_size_date_like_rows=size_dates, span_diagnostics=dict(span_counts),
                  spans_by_label={k: dict(v) for k, v in spans_by_label.items()},
                  within_split_conflicting_label_groups=len(conflicts),
                  within_split_conflicting_label_rows=sum(text_key(t, "nfc_lower") in conflicts for t in texts))
    return result, issues


def overlap(left_rows, right_rows, field, profile="nfc_lower"):
    a = Counter(text_key(row[field], profile) for row in left_rows if row[field].strip())
    b = Counter(text_key(row[field], profile) for row in right_rows if row[field].strip())
    common = a.keys() & b.keys()
    return {"shared_unique": len(common), "left_rows": sum(a[k] for k in common),
            "right_rows": sum(b[k] for k in common)}


def split_overlaps(views):
    results = []
    for left, right in itertools.combinations(views, 2):
        for field in ("review", "reviewer_id", "company_name"):
            profiles = ("raw", "whitespace", "nfc_lower") if field == "review" else ("nfc_lower",)
            for profile in profiles:
                results.append({"left": left, "right": right, "field": field, "profile": profile,
                                **overlap(views[left], views[right], field, profile)})
    return results


def cross_source_overlaps(views, manifest):
    profiles = ("whitespace", "nfc_lower")
    native = {p: {s: Counter(text_key(row["review"], p) for row in rows if row["review"].strip())
                  for s, rows in views.items()} for p in profiles}
    results = []
    for snapshot in manifest["snapshots"]:
        if snapshot["status"] != "available" or not snapshot.get("text_column") or snapshot.get("kind") == "annotation_metadata":
            continue
        path = ROOT / snapshot["path"]
        if sha256(path) != snapshot["sha256"]:
            raise ValueError("Historical source snapshot changed")
        _, rows = read_csv(path)
        for profile in profiles:
            old = Counter(text_key(row[snapshot["text_column"]], profile) for row in rows if row[snapshot["text_column"]].strip())
            for split in views:
                common = native[profile][split].keys() & old.keys()
                results.append({"new_split": split, "reference_dataset": snapshot["dataset"],
                                "reference_split": snapshot["split"], "profile": profile,
                                "shared_unique": len(common), "new_rows": sum(native[profile][split][k] for k in common),
                                "reference_rows": sum(old[k] for k in common)})
    return results


def frozen_training_inputs():
    files = ["configs/full_dev_v1.json", "configs/aux_ablation_v1.json", "audits/source_manifest.json",
             "data/processed/pilot_v1/manifest.json", "src/train_full.py", "src/train.py", "src/model.py", "src/alignment.py"]
    readiness = read_json(ROOT / "audits/aux_ablation_readiness_20261010.json")
    files.extend(readiness["cache_sha256"])
    return {file: sha256(ROOT / file) for file in files}


def token_audit(views, config):
    from pyvi import ViTokenizer
    from transformers import AutoTokenizer
    base = read_json(ROOT / "configs/full_dev_v1.json")
    tokenizer = AutoTokenizer.from_pretrained(base["model_name"], revision=base["model_revision"],
                                             local_files_only=True, use_fast=False)
    special = tokenizer.num_special_tokens_to_add(pair=False)
    results = {}
    policy = config["token_audit"]
    if any(split not in {"train", "dev"} for split in policy["splits"]):
        raise ValueError("Test tokenization is forbidden")
    for split in policy["splits"]:
        selected = sorted(enumerate(views[split]), key=lambda item: hashlib.sha256(
            f"{policy['seed']}:{split}:{item[0]}".encode()).hexdigest())[:policy["sample_per_split"]]
        lengths, dropped = [], {length: 0 for length in policy["max_lengths"]}
        for _, row in selected:
            tokens = tokenizer.tokenize(ViTokenizer.tokenize(row["review"]))
            lengths.append(len(tokens) + special)
            for length in dropped:
                dropped[length] += len(tokens) + special > length
        results[split] = {"sample_size": len(selected), "full_rows": len(views[split]),
                          "length_with_special_tokens": length_summary(lengths),
                          "truncated_sample_rows_by_max_length": dropped,
                          "scope": "Deterministic unstratified development diagnostic sample, not a census or a tuned length choice"}
    return {"model": base["model_name"], "revision": base["model_revision"],
            "preprocessing": "Temporary in-memory PyVi segmentation only; no dataset rewrite or cache reuse", **results}


def render_report(report):
    lines = ["# ViCorpReviews Receipt And Integrity Audit", "", "Date: 11 October 2026 (Asia/Bangkok).",
             "", "Scope: CPU-only dataset analysis. No training or test model evaluation.",
             "Original delivered files and the active journal suite remain unchanged.", "",
             "## Receipt And Scope", "", report["receipt"], "",
             "Only HSD CSV files were supplied. No ABSA aspect labels, target taxonomy,"]
    lines += ["annotation guideline, author baselines or full paper accompanied this receipt.",
              "Private research copy only; do not redistribute raw data.", "", "## Train/Dev Distribution", "",
              "| Split | Rows | CLEAN | OFFENSIVE | HATE | Largest/smallest class |", "|---|---:|---:|---:|---:|---:|"]
    for split in ("train", "dev"):
        row = report["schemas"][split]
        counts = row["label_counts"]
        lines.append(f"| {split} | {row['rows']} | {counts.get('CLEAN', 0)} | {counts.get('OFFENSIVE', 0)} | {counts.get('HATE', 0)} | {row['imbalance_largest_to_smallest']:.2f} |")
    lines += ["", f"Test: {report['schemas']['test']['rows']} rows, structural/group checks only; labels/spans not used.",
              "", "## Quality And Evidence", ""]
    for split in ("train", "dev"):
        row = report["schemas"][split]
        spans = row["span_diagnostics"]
        lines += [f"- {split}: empty reviews {row['empty_review_rows']}; invalid labels {row['invalid_label_rows']};",
                  f"  NFC/lower redundant rows {row['duplicates']['nfc_lower']['redundant_rows']}; conflicting-label groups {row['within_split_conflicting_label_groups']}.",
                  f"- {split}: nonempty span rows {spans.get('nonempty_span_rows', 0)}; uniquely locatable nonempty rows {spans.get('nonempty_safe_unique_projection_rows', 0)};",
                  f"  unmatched phrase rows {spans.get('unmatched_entries_rows', 0)}; repeated-occurrence rows {spans.get('repeated_occurrence_entries_rows', 0)}.",
                  f"- {split}: company_size contains {row['company_size_date_like_rows']} date-like values; do not use this field as-is."]
    lines += ["", "Span strings are not author-provided character offsets. Repeated phrases cannot",
              "be mapped to a unique occurrence without additional annotation policy.",
              "Empty/nonempty spans do not automatically mean clean/hateful, or faithful explanations.",
              "", "## Overlap Checks", "",
              "| Left | Right | Field/profile | Shared groups | Left rows | Right rows |",
              "|---|---|---|---:|---:|---:|"]
    for entry in report["split_overlaps"]:
        if entry["profile"] == "nfc_lower":
            lines.append(f"| {entry['left']} | {entry['right']} | {entry['field']} | {entry['shared_unique']} | {entry['left_rows']} | {entry['right_rows']} |")
    lines += ["", "Shared company names are domain grouping, not automatic label leakage.",
              "The meaning of reviewer_id must be confirmed before treating it as a user group.",
              "Exact text reuse requires a protected-evaluation policy before training.", "",
              "Cross-source exact matches against all available historical text snapshots:"]
    positives = [entry for entry in report["cross_source_overlap"] if entry["profile"] == "nfc_lower" and entry["shared_unique"]]
    for entry in positives:
        lines.append(f"- New {entry['new_split']} vs {entry['reference_dataset']}/{entry['reference_split']}: {entry['shared_unique']} unique text(s), {entry['new_rows']} new rows.")
    if not positives:
        lines.append("- No NFC/lower exact matches found. This does not establish absence of near/semantic overlap.")
    lines += ["", "## Near-Duplicate Scope", "", json.dumps(report["near_duplicate"], indent=2),
              "", "## Token Length Diagnostic", "", json.dumps(report["token_length_audit"], indent=2),
              "", "## Go/No-Go", "",
              "Suitable candidate for workplace-domain and evidence-supervision research; NOT approved for training yet.",
              "Confirm label definitions, span occurrence convention, annotation provenance and author protocol.",
              "Keep external zero-shot transfer separate from adaptation using native train/dev.",
              "Do not import raw company/reviewer metadata, spans or category into classifier inputs.",
              "Do not create target labels from company_name: metadata is not a span-aligned target annotation.",
              "Resolve leakage policy, metrics and length controls before starting a new GPU queue.",
              "", "Full machine-readable evidence is in audit.json and source_manifest.json."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/vicorpreviews_audit_v1.json")
    parser.add_argument("--skip-near", action="store_true")
    parser.add_argument("--skip-token", action="store_true")
    args = parser.parse_args()
    config_path = within(ROOT, ROOT / args.config)
    config = read_json(config_path)
    if config["test_evaluation_allowed"] or config["training_approved"]:
        raise ValueError("This is audit-only authorization")
    output = within(ROOT, ROOT / config["output_dir"])
    if (output / "audit.json").exists():
        raise ValueError("Completed receipt audit exists; use a new audit ID instead of overwriting")
    frozen_before = frozen_training_inputs()
    source = Path(config["source_dir"]).resolve()
    views, schemas, issues, snapshots = {}, {}, [], {}
    for split, filename in config["files"].items():
        entry = clone_file(source / filename, ROOT / config["snapshot_dir"] / filename, source)
        columns, rows = read_csv(ROOT / entry["path"])
        views[split] = rows
        schemas[split], entries = schema_report(split, columns, rows, config)
        issues.extend(entries)
        snapshots[split] = entry
        print(f"Snapshot/schema verified: {split}, {len(rows)} rows; test labels not used", flush=True)
    snapshot_manifest = {"audit_id": config["audit_id"], "receipt": config["receipt"], "files": snapshots,
                         "terms": config["license_scope"], "official_revision": config["official_revision"]}
    write_json(output / "source_manifest.json", snapshot_manifest)
    historical_path = ROOT / "audits/source_manifest.json"
    historical = read_json(historical_path)
    cross = cross_source_overlaps(views, historical)
    # Reuse the established MinHash policy, with no labels or automatic exclusions.
    native = [{"name": f"vicorpreviews/{split}", "texts": [r["review"] for r in rows], "metadata_only": False}
              for split, rows in views.items()]
    existing_manifest_path = ROOT / "data/processed/pilot_v1/manifest.json"
    existing_manifest = read_json(existing_manifest_path)
    existing_train_path = ROOT / existing_manifest["files"]["train"]["path"]
    if sha256(existing_train_path) != existing_manifest["files"]["train"]["sha256"]:
        raise ValueError("Frozen existing training view changed")
    existing_train = [json.loads(line) for line in existing_train_path.read_text(encoding="utf-8").splitlines() if line]
    native.append({"name": "current_journal/guarded_train", "texts": [r["text"] for r in existing_train], "metadata_only": False})
    available_ram = psutil.virtual_memory().available / 1024**3
    if args.skip_near:
        pairs, near = [], {"status": "skipped", "candidate_scan_complete": False}
    elif available_ram < 3:
        pairs, near = [], {"status": "skipped_insufficient_host_memory", "available_gib": available_ram,
                           "candidate_scan_complete": False}
    else:
        pairs, near = near_duplicate_audit(native, read_json(ROOT / "configs/audit_policy.json")["near_duplicate"])
        near["scope"] = "All received native splits plus current guarded primary training; not every historical corpus for approximate matching"
    token = {"status": "skipped"} if args.skip_token else token_audit(views, config)
    frozen_after = frozen_training_inputs()
    if frozen_after != frozen_before:
        raise ValueError("Active frozen training input changed during audit")
    for entry in snapshots.values():
        if sha256(Path(entry["source"])) != entry["sha256"] or sha256(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError("Delivered file or snapshot changed during audit")
    queue = read_json(ROOT / "experiments/aux_ablation_v1/queue_state.json")
    report = {"audit_id": config["audit_id"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "config_sha256": sha256(config_path), "audit_code_sha256": sha256(Path(__file__)),
              "receipt": config["receipt"], "source_manifest_sha256": sha256(output / "source_manifest.json"),
              "schemas": schemas, "split_overlaps": split_overlaps(views), "cross_source_overlap": cross,
              "near_duplicate": near, "token_length_audit": token,
              "historical_source_manifest_sha256": sha256(historical_path),
              "active_training_inputs_sha256": frozen_before, "active_training_inputs_unchanged": True,
              "delivered_files_unchanged": True, "test_labels_used": False, "test_spans_used": False,
              "test_examples_exported": False, "test_model_inference": False, "training_approved": False,
              "active_queue_at_audit_end": {k: queue.get(k) for k in ("state", "current", "completed_new_runs")},
              "limitations": ["Same label strings do not establish identical label ontology",
                              "Source/annotation guideline and baseline protocol not supplied",
                              "Near duplicate scan is approximate; group/semantic duplication is not fully ruled out",
                              "Received HSD files have no native ViTHSD-style target taxonomy or ABSA aspect labels"]}
    write_csv(output / "train_dev_span_issues.csv", issues, ["split", "row_index", "text_sha256", "reasons"])
    write_csv(output / "near_duplicate_candidates.csv", pairs, ["left_group_sha256", "right_group_sha256", "jaccard"])
    write_json(output / "audit.json", report)
    output.mkdir(parents=True, exist_ok=True)
    (output / "REPORT.md").write_text(render_report(report), encoding="utf-8")
    print(json.dumps({"report": str(output / "REPORT.md"), "train": schemas["train"]["label_counts"],
                      "dev": schemas["dev"]["label_counts"], "test_rows": schemas["test"]["rows"],
                      "near_pairs": near.get("verified_pairs"), "frozen_training_unchanged": True,
                      "test_labels_used": False}, indent=2), flush=True)


if __name__ == "__main__":
    main()
