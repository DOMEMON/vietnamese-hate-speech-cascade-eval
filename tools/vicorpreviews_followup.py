"""Read-only follow-up diagnostics/proposals; never changes labels or split membership."""
from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_csv, read_json, sha256, text_id, text_key, write_csv, write_json
from tools.audit_vicorpreviews import occurrences, span_diagnostic


def without_accents(value):
    return "".join(c for c in unicodedata.normalize("NFD", value.casefold())
                   if unicodedata.category(c) != "Mn").replace("\u0111", "d")


def main():
    config = read_json(ROOT / "configs/vicorpreviews_audit_v1.json")
    output = ROOT / config["output_dir"]
    source = read_json(output / "source_manifest.json")
    views = {}
    for split, entry in source["files"].items():
        path = ROOT / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError("Received snapshot changed")
        _, views[split] = read_csv(path)
    report = {"audit_sha256": sha256(output / "audit.json"), "test_labels_used": False,
              "annotations_changed": False, "proposals_applied": False, "splits": {}}
    for split in ("train", "dev"):
        counts, missing_by_label = Counter(), Counter()
        for row in views[split]:
            text = row["review"]
            has_placeholder = "[PERSON]" in text or "[COMPANY]" in text
            counts["rows_with_person_or_company_placeholder"] += has_placeholder
            if not row["toxic_spans"].strip():
                missing_by_label[row["category"]] += 1
            diag = span_diagnostic(text, row["toxic_spans"])
            if diag["status"] != "valid":
                continue
            if diag["unmatched_entries"]:
                counts["unmatched_rows_with_placeholder"] += has_placeholder
            spans = json.loads(row["toxic_spans"])
            for span in spans:
                if occurrences(text, span):
                    continue
                counts["unmatched_entries"] += 1
                nfc_text, nfc_span = unicodedata.normalize("NFC", text), unicodedata.normalize("NFC", span)
                if nfc_span in nfc_text:
                    reason = "nfc_only"
                elif " ".join(nfc_span.split()) in " ".join(nfc_text.split()):
                    reason = "whitespace_after_nfc"
                elif " ".join(nfc_span.casefold().split()) in " ".join(nfc_text.casefold().split()):
                    reason = "case_whitespace_after_nfc"
                elif without_accents(nfc_span) in without_accents(nfc_text):
                    reason = "diacritic_insensitive_candidate_not_safe_repair"
                else:
                    reason = "still_unmatched"
                counts[reason] += 1
                company = row["company_name"].strip().casefold()
                if "[COMPANY]" in text and company and len(company) >= 3 and company in span.casefold():
                    counts["unmatched_entry_contains_metadata_company_while_review_masked"] += 1
        report["splits"][split] = {"diagnostic_counts": dict(counts),
                                   "missing_span_field_by_category": dict(missing_by_label),
                                   "caution": "Placeholder co-occurrence does not prove the cause of all mismatches; no fuzzy offset repair applied"}
    protected = {text_key(r["review"], "nfc_lower") for split in ("dev", "test") for r in views[split]}
    labels = defaultdict(set)
    for row in views["train"]:
        labels[text_key(row["review"], "nfc_lower")].add(row["category"])
    proposals, counts, seen = [], Counter(), set()
    for index, row in enumerate(views["train"]):
        key = text_key(row["review"], "nfc_lower")
        reasons = []
        if key in protected:
            reasons.append("exact_text_in_protected_dev_or_test")
        if len(labels[key]) > 1:
            reasons.append("conflicting_main_labels_for_identical_text")
        if key in seen:
            reasons.append("repeated_training_text")
        seen.add(key)
        if reasons:
            proposals.append({"row_index": index, "text_group_sha256": text_id(key), "reasons": ";".join(reasons)})
            counts.update(reasons)
    report["classification_hygiene_proposal"] = {
        "scope": "Exact-text training-only proposals, not applied and not a complete near-duplicate policy",
        "train_rows": len(views["train"]), "proposed_review_or_exclusion_rows": len(proposals),
        "remaining_if_all_proposals_accepted": len(views["train"]) - len(proposals),
        "nonexclusive_reason_counts": dict(counts),
        "span_policy": "Keep otherwise valid class-labeled rows; mask unusable auxiliary span loss instead of dropping every bad-span row",
        "dev_test_policy": "Keep official dev/test intact; do not select records by test labels or predictions"}
    write_csv(output / "train_hygiene_proposals.csv", proposals, ["row_index", "text_group_sha256", "reasons"])
    write_json(output / "followup_diagnostics.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
