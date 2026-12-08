"""Read-only native train/dev views and isolated tensor bundles."""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import torch

from .train import Tensors, stable_subset
from tools.audit_common import ROOT, read_json, sha256, within
from tools.prepare_vicorpreviews_v1 import Groups

DATA_DIR = ROOT / "data/processed/vicorpreviews_native_v1"
PROTOCOL_ID = "vicorpreviews_native_dev_v1_20261012"


def validate_config(config):
    if (config["test_evaluation_allowed"] or config["protocol_id"] != PROTOCOL_ID
            or config.get("native_arm") not in {"m0", "ms"} or config["max_length"] != 256
            or config["target_loss_weight"] != 0 or config["variants"] != ["multitask"]
            or config["span_loss_weight"] != (0.0 if config["native_arm"] == "m0" else 0.1)
            or (ROOT / config["data_dir"]).resolve() != DATA_DIR.resolve()):
        raise ValueError("Invalid native train/dev configuration")


def attach_groups(views, edges):
    groups, model_members = Groups(), {}
    for left, right in edges:
        groups.union(left, right)
    for rows in views.values():
        for row in rows:
            ident, model = row["text_group_sha256"], row["model_group_sha256"]
            groups.union(ident, model_members.setdefault(model, ident))
    result = {name: [dict(row, group_id=groups.find(row["text_group_sha256"])) for row in rows]
              for name, rows in views.items()}
    validate_views(result)
    return result


def validate_views(views):
    if set(views) != {"train", "dev"} or any(not rows for rows in views.values()):
        raise ValueError("Only nonempty native train/dev views are allowed")
    for name, rows in views.items():
        if len({r["row_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate native row IDs")
        for row in rows:
            if (row["source_split"] != name or not row["row_id"].startswith(f"vicorpreviews/{name}:")
                    or row["target_labels"] != [-100] * 5
                    or row["main_label"] != {"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2}.get(row["category"])
                    or row["span_loss_mask"] != (row["span_indices"] is not None)):
                raise ValueError("Native annotation/split contract violated")
    if {r["group_id"] for r in views["train"]} & {r["group_id"] for r in views["dev"]}:
        raise ValueError("Protected native train/dev component overlap")


def fingerprint(rows):
    return hashlib.sha256(json.dumps([r["row_id"] for r in rows]).encode()).hexdigest()


def read_native_views(config):
    validate_config(config)
    manifest_path = DATA_DIR / "manifest.json"
    manifest = read_json(manifest_path)
    if (manifest["protocol_id"] != PROTOCOL_ID or manifest["test_loaded"]
            or set(manifest["files"]) != {"train", "dev"}):
        raise ValueError("Unexpected native manifest scope")
    views, fingerprints = {}, {}
    for name in ("train", "dev"):
        entry = manifest["files"][name]
        path = within(DATA_DIR, ROOT / entry["path"])
        if path.resolve() != (DATA_DIR / f"{name}.jsonl").resolve() or sha256(path) != entry["sha256"]:
            raise ValueError("Native view changed or redirected")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != entry["rows"]:
            raise ValueError("Native view count changed")
        views[name] = stable_subset(rows, config[f"{name}_limit"], config["subset_seed"], True)
        fingerprints[name] = fingerprint(views[name])
    validate_views(views)
    return views, fingerprints, sha256(manifest_path)


def tensor_audit(values, rows):
    return {"rows": len(rows), "target_annotation_rows": int(values["target_labels"].ge(0).any(1).sum()),
            "span_aligned_rows": int(values["span_labels"].ne(-100).any(1).sum()),
            "positive_span_rows": int(values["span_labels"].eq(1).any(1).sum()),
            "positive_span_tokens": int(values["span_labels"].eq(1).sum()),
            "negative_span_tokens": int(values["span_labels"].eq(0).sum()),
            "main_counts": dict(Counter(r["main_label"] for r in rows)), "test_loaded": False}


def select_tensors(values, saved_ids, rows, length=256):
    if set(values) != {"input_ids", "attention_mask", "main_labels", "target_labels", "span_labels"}:
        raise ValueError("Unexpected native tensor fields")
    lookup = {row_id: i for i, row_id in enumerate(saved_ids)}
    if len(lookup) != len(saved_ids) or any(v.shape[0] != len(saved_ids) or v.dtype != torch.long for v in values.values()):
        raise ValueError("Invalid tensor rows/schema")
    indices = [lookup[r["row_id"]] for r in rows]
    selected = {key: value[indices] for key, value in values.items()}
    if (selected["input_ids"].shape != (len(rows), length)
            or selected["span_labels"].shape != selected["input_ids"].shape
            or selected["attention_mask"].shape != selected["input_ids"].shape
            or selected["target_labels"].shape != (len(rows), 5)
            or selected["main_labels"].tolist() != [r["main_label"] for r in rows]
            or not selected["target_labels"].eq(-100).all()
            or not torch.isin(selected["span_labels"], torch.tensor([-100, 0, 1])).all()
            or (selected["span_labels"].ne(-100) & selected["attention_mask"].eq(0)).any()):
        raise ValueError("Native tensor/gold/mask alignment mismatch")
    for i, row in enumerate(rows):
        if not row["span_loss_mask"] and selected["span_labels"][i].ne(-100).any():
            raise ValueError("Whole-row span mask was lost")
    return selected


def load_native_tensors(views, fingerprints, config):
    validate_config(config)
    validate_views(views)
    path = within(DATA_DIR, ROOT / config["native_bundle"])
    if sha256(path) != config["native_bundle_sha256"]:
        raise ValueError("Native tensor bundle changed")
    bundle = read_json(path)
    if bundle["test_loaded"] or bundle["max_length"] != 256 or set(bundle["tensors"]) != {"train", "dev"}:
        raise ValueError("Unexpected native tensor scope")
    datasets, audits = {}, {}
    for name, rows in views.items():
        entry = bundle["tensors"][name]
        tensor_path = within(DATA_DIR, ROOT / entry["path"])
        if sha256(tensor_path) != entry["sha256"] or fingerprint(rows) != fingerprints[name]:
            raise ValueError("Native tensors/fingerprint changed")
        full = torch.load(tensor_path, map_location="cpu", weights_only=True)
        values = select_tensors(full, bundle["row_ids"][name], rows)
        datasets[name] = Tensors(values)
        audits[name] = dict(tensor_audit(values, rows), subset_fingerprint=fingerprints[name],
                            tensor_sha256=entry["sha256"], full_alignment=bundle["alignment"][name])
    return datasets, audits
