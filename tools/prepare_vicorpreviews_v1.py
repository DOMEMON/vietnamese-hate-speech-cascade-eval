"""Private, CPU-only native ViCorpReviews views and train/dev alignment census."""
from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.alignment import IGNORE, encode_aligned, segmented_to_raw
from tools.audit_common import ROOT, read_csv, read_json, sha256, text_id, text_key, within
from tools.audit_vicorpreviews import length_summary, span_diagnostic

LABELS = {"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2}
LENGTHS = (128, 256)
DATA_DIR = ROOT / "data/processed/vicorpreviews_v1"
AUDIT_DIR = ROOT / "audits/vicorpreviews_preparation_v1"
RECEIPT_DIR = ROOT / "audits/vicorpreviews_20261011"
PROTOCOL = ROOT / "protocols/05_vicorpreviews_native_v1_20261011.md"
EDGE_COLUMNS = ["left_group_sha256", "right_group_sha256", "jaccard"]


def group_id(text):
    return text_id(text_key(text, "nfc_lower"))


class Groups:
    def __init__(self):
        self.parents = {}

    def find(self, value):
        self.parents.setdefault(value, value)
        while self.parents[value] != value:
            self.parents[value] = self.parents[self.parents[value]]
            value = self.parents[value]
        return value

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def phrase_offsets(text, value):
    """Only unambiguous verbatim phrases receive offsets; one failure masks all."""
    if value is None or not value.strip():
        return None, {"status": "missing", "safe_unique_projection": False}, ["missing_span_field"]
    diagnostic = span_diagnostic(text, value)
    reasons = []
    if diagnostic["status"] != "valid":
        reasons.append(diagnostic["status"])
    else:
        for key in ("unmatched_entries", "repeated_occurrence_entries", "duplicate_entries"):
            if diagnostic[key]:
                reasons.append(key)
    if not diagnostic["safe_unique_projection"]:
        return None, diagnostic, reasons
    indices = sorted({i for start, end in diagnostic["unique_intervals"] for i in range(start, end)})
    return indices, diagnostic, []


def adapt_row(source, split, index, segment):
    if split not in {"train", "dev"}:
        raise ValueError("Only train/dev may enter the annotation adapter")
    label = source["category"]
    if label not in LABELS:
        raise ValueError(f"Unexpected native label in {split} row {index}")
    raw = source["review"]
    indices, diagnostic, reasons = phrase_offsets(raw, source["toxic_spans"])
    model_text = segment(raw)
    _, mapping_issue = segmented_to_raw(raw, model_text)
    if mapping_issue:
        reasons.append(mapping_issue)
        indices = None
    return {
        "row_id": f"vicorpreviews/{split}:{index}", "source_split": split, "source_row_index": index,
        "text": raw, "model_text": model_text, "text_sha256": text_id(raw),
        "model_text_sha256": text_id(model_text), "text_group_sha256": group_id(raw),
        "model_group_sha256": group_id(model_text), "category": label, "main_label": LABELS[label],
        "target_labels": [IGNORE] * 5, "span_indices": indices,
        "span_loss_mask": indices is not None, "span_mask_reasons": reasons,
        "toxic_spans_raw": source["toxic_spans"], "span_diagnostic": diagnostic,
        "raw_span_intervals": diagnostic.get("unique_intervals") if diagnostic["safe_unique_projection"] else None,
        "segmentation_issue": mapping_issue,
        "source_refs": [f"vicorpreviews/{split}:{index}"],
    }


def read_test_hygiene(path, segment):
    """Never materialize test records or access category, spans, or metadata."""
    exact, model_pairs, rows = set(), set(), 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if columns.count("review") != 1:
            raise ValueError("Test requires exactly one review column")
        for record in reader:
            raw = record["review"]
            if not isinstance(raw, str):
                raise ValueError("Missing test review")
            ident = group_id(raw)
            exact.add(ident)
            # PyVi is used solely to hash potential input collisions, never for test BPE/statistics.
            model_pairs.add((ident, group_id(segment(raw))))
            rows += 1
    return {"exact": exact, "model_pairs": model_pairs, "rows": rows}


def load_edges(path, audit):
    near = audit["near_duplicate"]
    if not near.get("candidate_scan_complete") or near["policy"]["profile"] != "nfc_lower":
        raise ValueError("Complete NFC/lower receipt near audit required")
    columns, rows = read_csv(path)
    if columns != EDGE_COLUMNS or len(rows) != near["verified_pairs"]:
        raise ValueError("Near-edge schema or audited count mismatch")
    threshold = near["policy"]["verified_jaccard_threshold"]
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid verified threshold")
    edges = []
    for row in rows:
        left, right = (row[k] for k in EDGE_COLUMNS[:2])
        score = float(row["jaccard"])
        if any(not re.fullmatch(r"[0-9a-f]{64}", ident) for ident in (left, right)):
            raise ValueError("Invalid near-edge hash")
        if not math.isfinite(score) or not threshold <= score <= 1 or left == right:
            raise ValueError("Unverified or invalid near edge")
        edges.append((left, right))
    if len({tuple(sorted(edge)) for edge in edges}) != len(edges):
        raise ValueError("Repeated near edges")
    return edges


def guard_train(train, dev, test_hygiene, edges):
    protected = {r["text_group_sha256"] for r in dev} | test_hygiene["exact"]
    protected_models = {r["model_group_sha256"] for r in dev} | {m for _, m in test_hygiene["model_pairs"]}
    near_groups, groups = Groups(), Groups()
    for left, right in edges:
        near_groups.union(left, right)
        groups.union(left, right)
    protected_near = {near_groups.find(ident) for ident in protected}
    model_members = {}
    for ident, model in [(r["text_group_sha256"], r["model_group_sha256"]) for r in train + dev] + sorted(test_hygiene["model_pairs"]):
        groups.union(ident, model_members.setdefault(model, ident))
    protected_components = {groups.find(ident) for ident in protected}
    exact_labels, model_labels = defaultdict(set), defaultdict(set)
    for row in train:
        exact_labels[row["text_group_sha256"]].add(row["category"])
        model_labels[row["model_group_sha256"]].add(row["category"])
    kept, excluded, seen, seen_models = [], [], set(), set()
    counts = Counter()
    for row in train:
        ident, model = row["text_group_sha256"], row["model_group_sha256"]
        reasons = []
        if ident in protected:
            reasons.append("exact_text_in_protected_dev_or_test")
        if len(exact_labels[ident]) > 1:
            reasons.append("conflicting_main_labels_for_identical_text")
        if ident in seen:
            reasons.append("repeated_training_text")
        if ident not in protected and near_groups.find(ident) in protected_near:
            reasons.append("verified_near_component_in_protected_dev_or_test")
        if model in protected_models:
            reasons.append("model_text_in_protected_dev_or_test")
        if groups.find(ident) in protected_components and not any("protected" in reason for reason in reasons):
            reasons.append("combined_near_model_component_in_protected_dev_or_test")
        if len(model_labels[model]) > 1 and len(exact_labels[ident]) == 1:
            reasons.append("conflicting_main_labels_for_identical_model_text")
        if model in seen_models and ident not in seen:
            reasons.append("repeated_training_model_text")
        if not row["text"].strip() or not row["model_text"].strip():
            reasons.append("blank_training_text")
        seen.add(ident)
        seen_models.add(model)
        if reasons:
            counts.update(reasons)
            excluded.append({"row_id": row["row_id"], "source_row_index": row["source_row_index"],
                             "text_sha256": row["text_sha256"], "reasons": ";".join(reasons)})
        else:
            kept.append(row)
    if any(groups.find(r["text_group_sha256"]) in protected_components for r in kept):
        raise ValueError("Protected training component remains")
    if len({r["text_group_sha256"] for r in kept}) != len(kept):
        raise ValueError("Repeated training text remains")
    if len({r["model_group_sha256"] for r in kept}) != len(kept):
        raise ValueError("Repeated training model input remains")
    return kept, excluded, {
        "original_train_rows": len(train), "derived_train_rows": len(kept), "excluded_train_rows": len(excluded),
        "nonexclusive_reason_counts": dict(counts), "official_dev_rows_preserved": len(dev),
        "test_rows_used_only_for_hygiene": test_hygiene["rows"], "verified_edges_used": len(edges),
        "remaining_protected_train_components": 0, "remaining_repeated_train_texts": 0,
        "remaining_repeated_train_model_inputs": 0,
        "exact_conflicting_train_groups": sum(len(v) > 1 for v in exact_labels.values()),
        "dev_test_exact_groups_preserved": len({r["text_group_sha256"] for r in dev} & test_hygiene["exact"]),
    }


def alignment_census_row(row, tokenizer, lengths=LENGTHS):
    if row["source_split"] not in {"train", "dev"}:
        raise ValueError("Test PhoBERT tokenization is forbidden")
    if any(length <= tokenizer.num_special_tokens_to_add(pair=False) for length in lengths):
        raise ValueError("Length leaves no content tokens")
    full_length = len(tokenizer.tokenize(row["model_text"])) + tokenizer.num_special_tokens_to_add(pair=False)
    result = {"row_id": row["row_id"], "source_split": row["source_split"],
              "source_row_index": row["source_row_index"], "category": row["category"],
              "text_sha256": row["text_sha256"], "model_text_sha256": row["model_text_sha256"],
              "full_token_length": full_length, "span_adapter_available": row["span_loss_mask"],
              "span_mask_reasons": ";".join(row["span_mask_reasons"])}
    for length in lengths:
        encoded, audit = encode_aligned(row, tokenizer, length)
        if not row["span_loss_mask"] and any(v != IGNORE for v in encoded["span_labels"]):
            raise ValueError("Whole-row auxiliary mask violated")
        if encoded["target_labels"] != [IGNORE] * 5:
            raise ValueError("Native target labels must remain missing")
        if len(encoded["input_ids"]) != length or not audit["token_id_parity"]:
            raise ValueError("Invalid token alignment payload")
        result.update({f"truncated_{length}": audit["truncated"],
                       f"usable_span_{length}": any(v != IGNORE for v in encoded["span_labels"]),
                       f"positive_tokens_{length}": encoded["span_labels"].count(1),
                       f"supervised_tokens_{length}": sum(v != IGNORE for v in encoded["span_labels"]),
                       f"alignment_issue_{length}": audit["issue"] or ""})
    return result


def summarize(rows, census):
    summary = {}
    for label in ("ALL", *LABELS):
        selected = [r for r in rows if label == "ALL" or r["category"] == label]
        records = [census[r["row_id"]] for r in selected]
        spans = Counter(reason for r in selected for reason in r["span_mask_reasons"])
        summary[label] = {
            "rows": len(selected), "raw_unique_span_rows": sum(r["span_diagnostic"]["safe_unique_projection"] for r in selected),
            "raw_unique_nonempty_span_rows": sum(bool(r["raw_span_intervals"]) for r in selected),
            "explicit_empty_span_rows": sum(r["span_diagnostic"].get("empty", False) for r in selected),
            "missing_span_field_rows": sum(r["span_diagnostic"]["status"] == "missing" for r in selected),
            "adapter_span_available_rows": sum(r["span_loss_mask"] for r in selected),
            "adapter_span_masked_rows": sum(not r["span_loss_mask"] for r in selected),
            "span_mask_reason_counts": dict(spans),
            "placeholder_rows": sum("[PERSON]" in r["text"] or "[COMPANY]" in r["text"] for r in selected),
            "model_text_changed_rows": sum(r["text"] != r["model_text"] for r in selected),
            "full_token_length": length_summary([c["full_token_length"] for c in records]),
            "by_max_length": {},
        }
        for length in LENGTHS:
            summary[label]["by_max_length"][str(length)] = {
                "truncated_rows": sum(c[f"truncated_{length}"] for c in records),
                "usable_span_rows": sum(c[f"usable_span_{length}"] for c in records),
                "usable_positive_span_rows": sum(c[f"positive_tokens_{length}"] > 0 for c in records),
                "usable_empty_span_rows": sum(c[f"usable_span_{length}"] and c[f"positive_tokens_{length}"] == 0 for c in records),
                "whole_span_masked_rows": sum(not c[f"usable_span_{length}"] for c in records),
                "positive_tokens_retained": sum(c[f"positive_tokens_{length}"] for c in records),
                "supervised_tokens": sum(c[f"supervised_tokens_{length}"] for c in records),
                "alignment_issue_counts": dict(Counter(c[f"alignment_issue_{length}"] for c in records if c[f"alignment_issue_{length}"])),
            }
    return summary


def write_new_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def write_new_csv(path, rows, columns):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_new_rows(path, rows):
    if path.name not in {"train.jsonl", "dev.jsonl"} or any(r["source_split"] != path.stem for r in rows):
        raise ValueError("Only split-matched train/dev exports are allowed")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "rows": len(rows)}


def reserve_outputs(data_dir, audit_dir):
    for path in (data_dir, audit_dir):
        within(ROOT, path)
        if path.exists():
            raise ValueError(f"Refusing existing output directory: {path}")
    data_dir.mkdir(parents=True, exist_ok=False)
    audit_dir.mkdir(parents=True, exist_ok=False)


def load_tokenizer():
    from huggingface_hub import try_to_load_from_cache
    from pyvi import ViTokenizer
    from transformers import AutoTokenizer

    config = read_json(ROOT / "configs/full_dev_v1.json")
    name, revision = config["model_name"], config["model_revision"]
    if name != "vinai/phobert-base":
        raise ValueError("This preparation requires the audited PhoBERT model")
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True, use_fast=False)
    model_config_path = try_to_load_from_cache(name, "config.json", revision=revision)
    if not isinstance(model_config_path, str):
        raise ValueError("Local model configuration required to validate length ceiling")
    model_config = read_json(Path(model_config_path))
    ceiling = model_config["max_position_embeddings"] - model_config["pad_token_id"] - 1
    if max(LENGTHS) > ceiling:
        raise ValueError("Census length exceeds encoder position capacity")
    package = Path(ViTokenizer.__file__).parent
    inputs = [Path(tokenizer.vocab_file), Path(tokenizer.merges_file), Path(model_config_path),
              Path(ViTokenizer.__file__), package / "models/pyvi3.pkl", package / "models/words.txt"]
    return tokenizer, {"model_name": name, "model_revision": revision, "use_fast": False,
                       "local_files_only": True, "max_lengths": list(LENGTHS), "encoder_length_ceiling": ceiling,
                       "resource_sha256": {str(path): sha256(path) for path in inputs},
                       "versions": {name: importlib.metadata.version(name) for name in
                                    ("transformers", "pyvi", "numpy", "python-crfsuite", "sklearn-crfsuite")}}


def main():
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}.items():
        os.environ[key] = value
    for path in (DATA_DIR, AUDIT_DIR):
        if path.exists():
            raise ValueError(f"Refusing existing output directory: {path}")
    from pyvi import ViTokenizer

    manifest_path, audit_path = RECEIPT_DIR / "source_manifest.json", RECEIPT_DIR / "audit.json"
    edge_path = RECEIPT_DIR / "near_duplicate_candidates.csv"
    manifest, receipt = read_json(manifest_path), read_json(audit_path)
    if receipt["source_manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Receipt source manifest is stale")
    config_path = ROOT / "configs/vicorpreviews_audit_v1.json"
    if receipt["config_sha256"] != sha256(config_path) or read_json(config_path)["expected_labels"] != list(LABELS):
        raise ValueError("Receipt config or native ontology changed")
    dependencies = [Path(__file__), ROOT / "tests/test_vicorpreviews_preparation.py", PROTOCOL,
                    ROOT / "src/alignment.py", ROOT / "tools/audit_common.py", ROOT / "tools/audit_vicorpreviews.py",
                    ROOT / "tools/audit_datasets.py", ROOT / "configs/full_dev_v1.json",
                    config_path, manifest_path, audit_path, edge_path]
    before = {str(path): sha256(path) for path in dependencies}
    sources = {}
    for split in ("train", "dev", "test"):
        entry = manifest["files"][split]
        snapshot = within(ROOT, ROOT / entry["path"])
        source = Path(entry["source"])
        for path in (source, snapshot):
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"Received source/snapshot changed: {split}")
            before[str(path)] = entry["sha256"]
        sources[split] = {**entry, "original_sha256": entry["sha256"], "snapshot_sha256": entry["sha256"]}
    edges = load_edges(edge_path, receipt)
    tokenizer, tokenizer_info = load_tokenizer()
    before.update(tokenizer_info["resource_sha256"])
    original = {}
    for split in ("train", "dev"):
        columns, source_rows = read_csv(ROOT / sources[split]["path"])
        if not {"review", "category", "toxic_spans"}.issubset(columns):
            raise ValueError("Missing native annotation columns")
        if len(source_rows) != receipt["schemas"][split]["rows"]:
            raise ValueError("Receipt row count changed")
        original[split] = []
        for index, source_row in enumerate(source_rows):
            original[split].append(adapt_row(source_row, split, index, ViTokenizer.tokenize))
            if (index + 1) % 2000 == 0:
                print(f"Raw offset/segmentation preparation: {split} {index + 1}/{len(source_rows)}", flush=True)
        del source_rows
    test = read_test_hygiene(ROOT / sources["test"]["path"], ViTokenizer.tokenize)
    if test["rows"] != receipt["schemas"]["test"]["rows"]:
        raise ValueError("Receipt test row count changed")
    train, exclusions, hygiene = guard_train(original["train"], original["dev"], test, edges)
    del test
    derived = {"train": train, "dev": original["dev"]}
    kept = {r["row_id"] for rows in derived.values() for r in rows}
    census = {}
    for split, rows in original.items():
        for position, row in enumerate(rows, 1):
            result = alignment_census_row(row, tokenizer)
            result["included_in_derived"] = row["row_id"] in kept
            census[row["row_id"]] = result
            if position % 1000 == 0:
                print(f"CPU PhoBERT census: {split} {position}/{len(rows)}", flush=True)
    summaries = {"original": {s: summarize(rows, census) for s, rows in original.items()},
                 "derived": {s: summarize(rows, census) for s, rows in derived.items()}}
    changed = [path for path, digest in before.items() if sha256(Path(path)) != digest]
    if changed:
        raise ValueError("Read-only preparation inputs changed concurrently; no outputs published: " + ", ".join(changed))
    reserve_outputs(DATA_DIR, AUDIT_DIR)
    files = {split: write_new_rows(DATA_DIR / f"{split}.jsonl", rows) for split, rows in derived.items()}
    write_new_csv(AUDIT_DIR / "train_exclusions.csv", exclusions,
                  ["row_id", "source_row_index", "text_sha256", "reasons"])
    census_rows = list(census.values())
    write_new_csv(AUDIT_DIR / "train_dev_alignment_census.csv", census_rows, list(census_rows[0]))
    output_manifest = {
        "preparation_id": "vicorpreviews_native_v1_20261011", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": files, "native_label_to_id": LABELS, "target_labels": [IGNORE] * 5,
        "target_semantics": "Missing; five slots are compatibility shape, not a native target ontology",
        "sources": sources, "input_sha256": before, "tokenizer": tokenizer_info,
        "hygiene": hygiene, "census": summaries,
        "official_dev_fully_preserved": True, "source_and_dependency_hashes_unchanged": True,
        "test_labels_used": False, "test_spans_used": False, "test_metadata_used": False,
        "test_examples_exported": False, "test_phobert_tokenization": False, "test_model_inference": False,
        "test_pyvi_segmentation_for_equality_hygiene_only": True, "training_run": False, "gpu_used": False,
        "privacy": manifest["terms"],
        "limitations": [
            "Native class names are not evidence of ontology equivalence with ViHSD; annotation guidelines absent",
            "Approximate audited near edges are not exhaustive semantic-duplicate detection",
            "Receipt audit did not bind the edge CSV hash; schema/count/threshold checked and current hash frozen here",
            "Raw phrases are not author offsets; unmatched/repeated/duplicate phrases are never repaired",
            "PyVi model_text is preserved verbatim, including bracket spacing and NFC changes; raw text is untouched",
            "Nonspace-changing segmentation masks whole auxiliary span loss; classification rows remain eligible",
            "Existing alignment retains visible span tokens under partial truncation; losing all positives masks the row",
            "All official dev rows, including duplicates and unusable spans, remain present",
            "No target/ABSA annotation inferred from metadata; no native classifier training or test evaluation performed",
            "128/256 are census controls, not a model-selection result; 512 exceeds this encoder's 256-token capacity",
        ],
    }
    write_new_json(DATA_DIR / "manifest.json", output_manifest)
    report = {**output_manifest, "derived_manifest_sha256": sha256(DATA_DIR / "manifest.json"),
              "audit_output_sha256": {name: sha256(AUDIT_DIR / name) for name in
                                      ("train_exclusions.csv", "train_dev_alignment_census.csv")}}
    write_new_json(AUDIT_DIR / "preparation.json", report)
    lines = ["# ViCorpReviews Native Preparation V1", "", "Private local research data; no redistribution.", "",
             "CPU-only preparation and real PhoBERT census. No training, test labels/spans or test BPE/inference.",
             "Test review text was streamed only for exact and PyVi-segmented equality hygiene.", "",
             f"Train: {hygiene['original_train_rows']} -> {hygiene['derived_train_rows']} ({len(exclusions)} exclusions).",
             f"Official dev: {len(derived['dev'])} rows, fully preserved.", "",
             "| Derived split | Class | Rows | Raw unique nonempty spans | Usable spans @128 | Truncated @128 | Usable spans @256 | Truncated @256 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for split in ("train", "dev"):
        for label in LABELS:
            s = summaries["derived"][split][label]
            a, b = s["by_max_length"]["128"], s["by_max_length"]["256"]
            lines.append(f"| {split} | {label} | {s['rows']} | {s['raw_unique_nonempty_span_rows']} | {a['usable_span_rows']} | {a['truncated_rows']} | {b['usable_span_rows']} | {b['truncated_rows']} |")
    lines += ["", "Usable span rows include explicit-empty negative supervision, not only positive evidence.",
              "", "## Nonexclusive Exclusion Reasons", ""]
    lines += [f"- {key}: {value}" for key, value in hygiene["nonexclusive_reason_counts"].items()]
    lines += ["", "## Limitations", ""] + [f"- {value}" for value in output_manifest["limitations"]]
    lines += ["", "Original/derived file hashes, per-class original and derived census, runtime versions, and resource hashes are in preparation.json.",
              "Only new preparation outputs were written; no existing training code/config/cache/dataset was modified."]
    with (AUDIT_DIR / "REPORT.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")
    print(json.dumps({"hygiene": hygiene, "derived_files": files, "report": str(AUDIT_DIR / "REPORT.md")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
