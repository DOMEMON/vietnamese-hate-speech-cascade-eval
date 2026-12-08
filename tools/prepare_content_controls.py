from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.content_data import change_annotations, validate_control
from src.train import read_views
from tools.audit_common import ROOT, clone_file, read_json, sha256, store_immutable, within


def immutable_json(path, value):
    return store_immutable(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def save_tensors(path, values):
    if path.exists():
        previous = torch.load(path, map_location="cpu", weights_only=True)
        if previous.keys() != values.keys() or any(not torch.equal(previous[k], v) for k, v in values.items()):
            raise ValueError("Existing derived tensors differ")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(values, path)
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}


def main():
    torch.set_num_threads(2)
    master = read_json(ROOT / "configs/content_controls_v1.json")
    source_path = ROOT / master["base_config"]
    if sha256(source_path) != master["base_config_sha256"] or master["test_evaluation_allowed"]:
        raise ValueError("Invalid frozen base")
    base = read_json(source_path)
    views, fingerprints, data_hash = read_views(base)
    analysis = read_json(ROOT / master["reference_analysis"])
    protected = analysis["provenance"]["input_sha256"]
    for name, digest in protected.items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Reference evidence changed: {name}")
    ready = read_json(ROOT / "audits/aux_ablation_readiness_20261010.json")
    destination = within(ROOT, ROOT / master["data_dir"])
    source_manifest = read_json(ROOT / base["data_dir"] / "manifest.json")
    manifest = dict(source_manifest, files={})
    manifest["source_data_manifest_sha256"] = data_hash
    for name, entry in source_manifest["files"].items():
        copy = clone_file(ROOT / entry["path"], destination / "views" / f"{name}.jsonl", ROOT)
        manifest["files"][name] = {"path": copy["path"], "sha256": copy["sha256"], "rows": entry["rows"]}
    immutable_json(destination / "manifest.json", manifest)
    originals, alignment, source_tensors = {}, {}, {}
    for name, fingerprint in fingerprints.items():
        candidates = []
        for relative in ready["cache_sha256"]:
            path = ROOT / relative
            if path.suffix == ".json":
                audit = read_json(path)
                if audit["cache_identity"]["rows"] == fingerprint:
                    candidates.append((path.with_suffix(".pt"), audit))
        if len(candidates) != 1:
            raise ValueError("Expected one frozen tensor cache per split")
        path, alignment[name] = candidates[0]
        originals[name] = torch.load(path, map_location="cpu", weights_only=True)
        source_tensors[name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
    tensors, diagnostics = {}, {}
    for arm in ("bridge", *master["arms"]):
        tensors[arm] = {}
        controlled, diagnostics[arm] = change_annotations(originals["train"], arm, master["intervention_seeds"][arm])
        validate_control(originals["train"], controlled, arm)
        tensors[arm]["train"] = save_tensors(destination / "tensors" / arm / "train.pt", controlled)
        if arm == "bridge":
            for name in ("dev", "targets_dev", "spans_dev"):
                tensors[arm][name] = save_tensors(destination / "tensors" / arm / f"{name}.pt", originals[name])
    bundle = {"protocol_id": master["experiment_id"], "split_names": list(views),
              "row_ids": {name: [row["row_id"] for row in rows] for name, rows in views.items()},
              "source_tensors": source_tensors, "source_data_manifest_sha256": data_hash,
              "tensors": tensors, "alignment": alignment, "diagnostics": diagnostics,
              "test_loaded": False, "main_inputs_unchanged": True,
              "builder_sha256": sha256(Path(__file__)), "control_code_sha256": sha256(ROOT / "src/content_data.py")}
    bundle_path = destination / "bundle.json"
    bundle_hash = immutable_json(bundle_path, bundle)
    for arm in ("bridge", *master["arms"]):
        config = dict(base, experiment_id=f"{master['experiment_id']}_{arm}", variants=["multitask"],
                      data_dir=master["data_dir"], output_dir=f"{master['output_dir']}/{arm}",
                      smoke_output_dir=f"{master['smoke_output_dir']}/{arm}",
                      content_arm=arm, content_bundle=str(bundle_path.relative_to(ROOT)),
                      content_bundle_sha256=bundle_hash)
        immutable_json(ROOT / master["output_dir"] / "resolved_configs" / f"{arm}.json", config)
    for name, digest in protected.items():
        if sha256(ROOT / name) != digest:
            raise ValueError("A source changed during preparation")
    immutable_json(ROOT / "audits/content_controls_preparation_v1.json", {
        "source_inputs_unchanged": True, "source_hashes": protected,
        "bundle_sha256": bundle_hash, "diagnostics": diagnostics, "test_loaded": False})
    print(json.dumps({"prepared": master["data_dir"], "diagnostics": diagnostics, "test_loaded": False}, indent=2))


if __name__ == "__main__":
    main()
