"""Build an isolated, immutable CPU tensor bundle for fresh native M0/MS runs."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.alignment import encode_aligned
from src.train import stable_subset
from src.vicorpreviews_data import PROTOCOL_ID, attach_groups, fingerprint, tensor_audit
from tools.audit_common import ROOT, read_json, sha256, store_immutable, within
from tools.prepare_content_controls import immutable_json, save_tensors
from tools.prepare_vicorpreviews_v1 import load_edges, load_tokenizer


def main():
    torch.set_num_threads(2)
    master_path = ROOT / "configs/vicorpreviews_native_v1.json"
    master = read_json(master_path)
    if master["test_evaluation_allowed"] or master["max_length"] != 256:
        raise ValueError("Only audited native development scope is allowed")
    source_path = ROOT / master["preparation_manifest"]
    source = read_json(source_path)
    if (not source["source_and_dependency_hashes_unchanged"] or not source["official_dev_fully_preserved"]
            or source["test_labels_used"] or source["test_model_inference"]):
        raise ValueError("Native source preparation is not verified")
    inputs = dict(source["input_sha256"])
    paths = [source_path, master_path, ROOT / master["protocol"], Path(__file__),
             ROOT / "src/vicorpreviews_data.py", ROOT / "tools/prepare_content_controls.py",
             ROOT / "src/content_data.py"]
    inputs.update({str(p): sha256(p) for p in paths})
    for p, digest in inputs.items():
        if sha256(Path(p)) != digest:
            raise ValueError(f"Source dependency changed: {p}")
    if sha256(ROOT / master["base_config"]) != master["base_config_sha256"]:
        raise ValueError("Frozen base config changed")
    views = {}
    for name in ("train", "dev"):
        entry = source["files"][name]
        path = ROOT / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError("Prepared native source changed")
        inputs[str(path)] = entry["sha256"]
        views[name] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(views[name]) != {"train": 16913, "dev": 2120}[name]:
            raise ValueError("Unexpected prepared row count")
    edge_path = ROOT / "audits/vicorpreviews_20261011/near_duplicate_candidates.csv"
    audit_path = ROOT / "audits/vicorpreviews_20261011/audit.json"
    inputs.update({str(p): sha256(p) for p in (edge_path, audit_path)})
    views = attach_groups(views, load_edges(edge_path, read_json(audit_path)))
    base = read_json(ROOT / master["base_config"])
    views = {name: stable_subset(rows, 0, base["subset_seed"], True) for name, rows in views.items()}
    destination = within(ROOT, ROOT / master["data_dir"])
    files = {}
    for name, rows in views.items():
        payload = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        path = destination / f"{name}.jsonl"
        files[name] = {"path": str(path.relative_to(ROOT)), "sha256": store_immutable(path, payload), "rows": len(rows)}
    tokenizer, resources = load_tokenizer()
    inputs.update(resources["resource_sha256"])
    tensors, alignment = {}, {}
    for name, rows in views.items():
        encoded, issues, truncated = [], Counter(), 0
        for position, row in enumerate(rows, 1):
            values, audit = encode_aligned(row, tokenizer, 256)
            encoded.append(values)
            if audit["issue"]:
                issues[audit["issue"]] += 1
            truncated += audit["truncated"]
            if position % 2000 == 0:
                print(f"Native CPU encoding: {name} {position}/{len(rows)}", flush=True)
        values = {key: torch.tensor([r[key] for r in encoded], dtype=torch.long) for key in encoded[0]}
        stats = tensor_audit(values, rows)
        expected = source["census"]["derived"][name]["ALL"]["by_max_length"]["256"]
        if (stats["target_annotation_rows"] or stats["span_aligned_rows"] != expected["usable_span_rows"]
                or stats["positive_span_tokens"] != expected["positive_tokens_retained"]
                or truncated != expected["truncated_rows"]):
            raise ValueError("Native tensors do not reproduce the frozen census")
        alignment[name] = dict(stats, truncated_rows=truncated, issue_counts=dict(issues))
        tensors[name] = save_tensors(destination / "tensors" / f"{name}.pt", values)
    bundle = {"protocol_id": PROTOCOL_ID, "max_length": 256, "tensors": tensors,
              "row_ids": {name: [r["row_id"] for r in rows] for name, rows in views.items()},
              "fingerprints": {name: fingerprint(rows) for name, rows in views.items()},
              "alignment": alignment, "tokenizer": resources, "test_loaded": False,
              "input_sha256": inputs, "source_manifest_sha256": sha256(source_path)}
    bundle_path = destination / "bundle.json"
    bundle_sha = immutable_json(bundle_path, bundle)
    manifest = {"protocol_id": PROTOCOL_ID, "files": files, "test_loaded": False,
                "source_manifest_sha256": sha256(source_path), "official_dev_preserved": True,
                "native_label_to_id": source["native_label_to_id"], "target_annotations_available": False,
                "group_policy": "Receipt verified-near components plus identical canonical segmented inputs",
                "groups": {name: len({r["group_id"] for r in rows}) for name, rows in views.items()},
                "train_dev_group_overlap": 0, "bundle_sha256": bundle_sha}
    immutable_json(destination / "manifest.json", manifest)
    for arm in master["arms"]:
        config = dict(base, protocol_id=PROTOCOL_ID, experiment_id=f"{master['experiment_id']}_{arm}",
                      native_arm=arm, variants=["multitask"], data_dir=master["data_dir"],
                      output_dir=f"{master['output_dir']}/{arm}", smoke_output_dir=f"{master['smoke_output_dir']}/{arm}",
                      max_length=256, target_loss_weight=0.0, span_loss_weight=master["span_loss_weights"][arm],
                      native_bundle=str(bundle_path.relative_to(ROOT)), native_bundle_sha256=bundle_sha,
                      near_duplicate_policy=manifest["group_policy"])
        immutable_json(ROOT / master["output_dir"] / "resolved_configs" / f"{arm}.json", config)
    if any(sha256(Path(p)) != digest for p, digest in inputs.items()):
        raise ValueError("A source changed during CPU preparation")
    immutable_json(ROOT / "audits/vicorpreviews_native_preparation_v1.json", {
        "input_sha256": inputs, "bundle_sha256": bundle_sha, "manifest_sha256": sha256(destination / "manifest.json"),
        "alignment": alignment, "test_loaded": False, "original_inputs_unchanged": True})
    print(json.dumps({"prepared": master["data_dir"], "alignment": alignment, "groups": manifest["groups"]}, indent=2))


if __name__ == "__main__":
    main()
