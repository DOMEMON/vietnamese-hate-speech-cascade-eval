"""Prepare classification caches and tokenizer-only contamination checks."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from src.native_baselines import ARMS, REFERENCE, validate_config
from src.vicorpreviews_data import read_native_views, load_native_tensors
from tools.audit_common import ROOT, read_json, sha256, within
from tools.prepare_content_controls import immutable_json, save_tensors


def input_key(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def encode_rows(rows, tokenizer, text_field, limit=256):
    values = {"input_ids": [], "attention_mask": [], "main_labels": []}
    lengths, retained, unknown, keys = [], [], 0, []
    for row in rows:
        ids = tokenizer.encode(row[text_field], add_special_tokens=True, truncation=False)
        encoded = tokenizer(row[text_field], max_length=limit, truncation=True, padding="max_length")
        active = [i for i, m in zip(encoded["input_ids"], encoded["attention_mask"]) if m]
        values["input_ids"].append(encoded["input_ids"])
        values["attention_mask"].append(encoded["attention_mask"])
        values["main_labels"].append(row["main_label"])
        lengths.append(len(ids))
        retained.append(min(len(ids), limit) / max(1, len(ids)))
        unknown += active.count(tokenizer.unk_token_id)
        keys.append(input_key(active))
    return {k: torch.tensor(v, dtype=torch.long) for k, v in values.items()}, keys, {
        "rows": len(rows), "mean_full_token_length": statistics.mean(lengths),
        "max_full_token_length": max(lengths), "truncated_rows": sum(n > limit for n in lengths),
        "mean_retained_token_ratio": statistics.mean(retained), "unknown_tokens_retained": unknown,
        "duplicate_input_rows": len(keys) - len(set(keys))}


def protected_keys(path, tokenizers, segment):
    keys = {arm: set() for arm in tokenizers}
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (reader.fieldnames or []).count("review") != 1:
            raise ValueError("Missing protected review column")
        for row in reader:
            raw = row["review"]
            for arm, tokenizer in tokenizers.items():
                text = segment(raw) if ARMS[arm][2] == "model_text" else raw
                ids = tokenizer.encode(text, max_length=256, truncation=True, add_special_tokens=True)
                keys[arm].add(input_key(ids))
            count += 1
    return keys, count


def main():
    from pyvi import ViTokenizer
    torch.set_num_threads(2)
    master_path = ROOT / "configs/native_baselines_v1.json"
    master = read_json(master_path)
    if master["test_evaluation_allowed"] or master["seeds"] != [42, 2024, 3407]:
        raise ValueError("Invalid baseline scope")
    base = read_json(ROOT / REFERENCE)
    views, fingerprints, _ = read_native_views(base)
    original, _ = load_native_tensors(views, fingerprints, base)
    tokenizers, resources = {}, {}
    for arm, (name, revision, _) in ARMS.items():
        snapshot = Path(snapshot_download(name, revision=revision, local_files_only=True))
        files = [p for p in snapshot.iterdir() if p.is_file() and p.suffix in (".json", ".txt", ".model", ".bin", ".md", ".codes")]
        resources[arm] = {str(p): sha256(p) for p in files}
        tokenizers[arm] = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True, use_fast=False)
    receipt_path = ROOT / "audits/vicorpreviews_20261011/source_manifest.json"
    receipt = read_json(receipt_path)
    inputs = {str(p): sha256(p) for p in [master_path, ROOT / master["protocol"], ROOT / REFERENCE,
              ROOT / "data/processed/vicorpreviews_native_v1/manifest.json", receipt_path,
              ROOT / "src/native_baselines.py", Path(__file__)]}
    for item in receipt["files"].values():
        snapshot = ROOT / item["path"]
        if sha256(snapshot) != item["sha256"]:
            raise ValueError("Received snapshot identity changed")
        inputs[str(snapshot)] = item["sha256"]
    protected, protected_count = protected_keys(ROOT / receipt["files"]["test"]["path"], tokenizers, ViTokenizer.tokenize)
    preparation = {"arms": {}, "input_sha256": inputs, "test_loaded": False,
                   "test_text_tokenization_for_hygiene_only": True,
                   "test_labels_used": False, "test_model_inference": False,
                   "protected_rows_hashed": protected_count}
    for arm, (_, _, field) in ARMS.items():
        tensors, keys, census = {}, {}, {}
        dest = within(ROOT, ROOT / master["data_dir"] / arm)
        for split, rows in views.items():
            print(f"Encoding {arm}/{split}: {len(rows)}", flush=True)
            values, keys[split], census[split] = encode_rows(rows, tokenizers[arm], field)
            if arm == "phobert_linear" and any(not torch.equal(values[k], original[split].values[k]) for k in values):
                raise ValueError("PhoBERT classifier tokens differ from historical native tensors")
            tensors[split] = save_tensors(dest / f"{split}.pt", values)
        overlap = {"train_dev": len(set(keys["train"]) & set(keys["dev"])),
                   "train_test": len(set(keys["train"]) & protected[arm]),
                   "dev_test": len(set(keys["dev"]) & protected[arm])}
        audit = {"census": census, "tokenized_input_overlap": overlap,
                 "train_dev_groups_disjoint": True, "fingerprints": fingerprints}
        preparation["arms"][arm] = audit
        if overlap["train_dev"] or overlap["train_test"]:
            from tools.audit_common import write_json
            write_json(ROOT / master["output_dir"] / "preparation_blocked.json", preparation)
            raise ValueError(f"Protected input collision: {arm}: {overlap}")
        bundle = {"tensors": tensors, "row_ids": {s: [r["row_id"] for r in rows] for s, rows in views.items()},
                  "fingerprints": fingerprints, "audit": audit, "resources": resources[arm],
                  "test_loaded": False, "test_labels_used": False}
        bundle_path = dest / "bundle.json"
        digest = immutable_json(bundle_path, bundle)
        config = dict(base, experiment_id=master["experiment_id"] + "_" + arm,
                      baseline_arm=arm, reference_config=REFERENCE, variants=["mean_linear"],
                      model_name=ARMS[arm][0], model_revision=ARMS[arm][1], text_field=field,
                      output_dir=master["output_dir"] + "/" + arm,
                      smoke_output_dir=master["smoke_output_dir"] + "/" + arm,
                      baseline_bundle=str(bundle_path.relative_to(ROOT)), baseline_bundle_sha256=digest)
        validate_config(config)
        immutable_json(ROOT / master["output_dir"] / "resolved_configs" / f"{arm}.json", config)
    for p, digest in inputs.items():
        if sha256(Path(p)) != digest:
            raise ValueError("Preparation source changed")
    immutable_json(ROOT / master["output_dir"] / "preparation.json", preparation)
    print(json.dumps({"prepared": True, "arms": preparation["arms"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
