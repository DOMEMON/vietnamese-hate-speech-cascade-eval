from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import platform
import statistics
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from audit_common import ROOT, clone_file, read_json, sha256, store_immutable, within, write_json


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "PAC-Journal-Source-Audit/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def clone_baseline(legacy: Path) -> tuple[dict, list[dict]]:
    phase = legacy / "imbalance_phase3_confirmation"
    assets = [
        (legacy / "ETE_RE/camera_ready/main.tex", "paper/main.tex"),
        (legacy / "ETE_RE/camera_ready/references.bib", "paper/references.bib"),
        (phase / "src/phase3_train.py", "src/phase3_train.py"),
        (phase / "src/phase3_evaluator.py", "src/phase3_evaluator.py"),
        (phase / "dataset/data_preprocessing.py", "src/data_preprocessing.py"),
        (phase / "analysis/phase3_test_results.json", "evidence/phase3_test_results.json"),
        (phase / "analysis/protocol_addendum.json", "evidence/protocol_addendum.json"),
        (phase / "analysis/promotion_decision.json", "evidence/promotion_decision.json"),
    ]
    files = [clone_file(source, ROOT / "reference/baseline" / target, legacy) for source, target in assets]
    tree = ast.parse((ROOT / "reference/baseline/src/phase3_train.py").read_text(encoding="utf-8-sig"))
    classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    if not {"PACModel", "AttentionPooler", "CnnPooler", "ExperimentConfig"}.issubset(classes):
        raise ValueError("Legacy trainer does not contain the expected PAC architecture")
    datasets = []
    historical = read_json(phase / "analysis/phase3_test_results.json")
    for split in ("train", "dev", "test"):
        item = clone_file(
            phase / f"dataset/{split}_preprocessed.csv",
            ROOT / f"data/source_snapshots/vihsd_legacy/{split}_preprocessed.csv", legacy,
        )
        expected = historical["dataset_hashes"][f"{split}_sha256"]
        if item["sha256"] != expected:
            raise ValueError(f"Legacy dataset no longer matches locked evidence: {split}")
        datasets.append({**item, "dataset": "vihsd_legacy", "split": split, "text_column": "free_text",
                         "label_column": "label_id", "labels": ["0", "1", "2"], "status": "available",
                         "allowed_for_training": False, "provenance": "Legacy preprocessed CSV including original free_text"})
    runs = []
    for method, prefix in (("rdrop_cb_drw", "P2_RDROP_CB_DRW"), ("cb_drw", "P2_CB_DRW_REFERENCE")):
        for seed in (42, 2024, 3407, 7, 1337):
            directory = within(legacy, phase / f"runs/{prefix}_seed{seed}")
            metadata = read_json(directory / "metadata.json")
            result = read_json(directory / "results.json")
            config = metadata["config"]
            if config["method"] != method or config["seed"] != seed:
                raise ValueError(f"Run identity mismatch: {directory}")
            for split in ("train", "dev"):
                if metadata["dataset_hashes"][split] != historical["dataset_hashes"][f"{split}_sha256"]:
                    raise ValueError(f"Run dataset mismatch: {directory}")
            evidence = []
            for filename in ("metadata.json", "results.json", "history.json"):
                evidence.append(clone_file(directory / filename,
                    ROOT / "reference/baseline/runs" / directory.name / filename, legacy))
            checkpoint = directory / "best_model.pt"
            checkpoint_before = sha256(checkpoint)
            runs.append({"method": method, "seed": seed, "config": config,
                         "best_epoch": result["best_epoch"], "elapsed_min": result.get("elapsed_min"),
                         "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_before,
                         "checkpoint_bytes": checkpoint.stat().st_size,
                         "checkpoint_copied": False, "evidence_files": evidence})
    summaries = {}
    for method, results in historical["methods"].items():
        official = {run["seed"]: run["official_test"] for run in results["runs"]}
        summaries[method] = {}
        for seeds, label in (((42, 2024, 3407), "matched_three_seed"), ((42, 2024, 3407, 7, 1337), "five_seed")):
            metrics = [official[seed]["f1_macro"] for seed in seeds]
            accuracies = [official[seed]["accuracy"] for seed in seeds]
            summaries[method][label] = {"seeds": seeds, "macro_f1_mean": statistics.mean(metrics),
                "macro_f1_sample_sd": statistics.stdev(metrics), "accuracy_mean": statistics.mean(accuracies),
                "accuracy_sample_sd": statistics.stdev(accuracies), "highest_macro_f1": max(metrics)}
    packages = {}
    for name in ("numpy", "pandas", "torch", "transformers", "scikit-learn", "datasketch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"legacy_root": str(legacy), "files": files, "runs": runs,
            "historical_test_summaries": summaries, "test_predictions_recomputed": False,
            "checkpoint_verification": "File hashes and metadata only; weights not loaded and inference not run",
            "environment_observed": {"python": platform.python_version(), "packages": packages}}, datasets


def acquire_dataset(source: dict, previous: dict, offline: bool = False, local_directory: Path | None = None) -> list[dict]:
    records = []
    if source["backend"] == "github":
        base = f"https://raw.githubusercontent.com/{source['repo']}/{source['revision']}"
        metadata_url = f"https://api.github.com/repos/{source['repo']}"
    else:
        base = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}"
        metadata_url = f"https://huggingface.co/api/datasets/{source['repo']}"
    metadata_error = None
    metadata_path = ROOT / f"reference/sources/{source['name']}/metadata.json"
    try:
        if not metadata_path.exists() and not offline:
            store_immutable(metadata_path, download(metadata_url))
    except (OSError, urllib.error.URLError) as error:
        metadata_error = type(error).__name__
    upstream_files = {}
    if local_directory is not None:
        if source["backend"] != "hf":
            raise ValueError("Local authorized ingestion is only configured for Hugging Face")
        tree_path = ROOT / f"reference/sources/{source['name']}/revision_tree.json"
        if not tree_path.exists():
            if offline:
                raise ValueError("Upstream revision tree required to verify local files; run once online")
            url = f"https://huggingface.co/api/datasets/{source['repo']}/tree/{source['revision']}?recursive=true"
            store_immutable(tree_path, download(url))
        upstream_files = {item["path"]: item for item in read_json(tree_path)}
    unavailable = None
    for split, filename in source["files"].items():
        path = ROOT / f"data/raw/{source['name']}" / filename
        record = {key: value for key, value in source.items() if key != "files"}
        record.update({"dataset": source["name"], "split": split, "remote_file": filename,
                       "path": str(path.relative_to(ROOT)), "allowed_for_training": False,
                       "source_url": base + "/" + urllib.parse.quote(filename, safe="/"),
                       "metadata_error": metadata_error})
        if unavailable:
            record.update({"status": "blocked_access", "reason": unavailable})
        else:
            try:
                expected = previous.get((source["name"], split), {}).get("sha256")
                if expected and path.exists() and sha256(path) != expected:
                    raise ValueError(f"Snapshot hash changed: {path}")
                if local_directory is not None:
                    source_path = within(ROOT, local_directory / filename)
                    payload = source_path.read_bytes()
                    upstream = upstream_files[filename]
                    if upstream.get("lfs"):
                        verified = hashlib.sha256(payload).hexdigest() == upstream["lfs"]["oid"]
                    else:
                        blob = b"blob " + str(len(payload)).encode("ascii") + b"\0" + payload
                        verified = hashlib.sha1(blob).hexdigest() == upstream["oid"]
                    if not verified or len(payload) != upstream["size"]:
                        raise ValueError(f"Local file differs from pinned upstream revision: {filename}")
                    record.update(clone_file(source_path, path, ROOT))
                    record["upstream_content_verified"] = True
                    record["ingestion"] = "User-downloaded authorized local file; no gate bypass"
                if path.exists():
                    record["sha256"] = sha256(path)
                    if expected and record["sha256"] != expected:
                        raise ValueError(f"Snapshot hash changed: {path}")
                    if local_directory is None:
                        for field in ("upstream_content_verified", "ingestion", "source", "source_unchanged_verified"):
                            old = previous.get((source["name"], split), {})
                            if field in old:
                                record[field] = old[field]
                elif offline:
                    record.update({"status": "unavailable_offline", "reason": "No cached local snapshot"})
                    records.append(record)
                    continue
                else:
                    payload = download(record["source_url"])
                    # Remote files are inert CSV snapshots, never imported as code.
                    if payload.lstrip().startswith((b"<!DOCTYPE", b"<html", b"version https://git-lfs")):
                        raise ValueError("Server returned HTML or an unresolved LFS pointer instead of CSV")
                    record["sha256"] = store_immutable(path, payload)
                record.update({"status": "available", "bytes": path.stat().st_size})
            except urllib.error.HTTPError as error:
                record.update({"status": "blocked_access" if error.code in (401, 403) else "download_failed",
                               "http_status": error.code})
                if error.code in (401, 403):
                    unavailable = f"HTTP {error.code}; authorized access required; gate not bypassed"
            except ValueError:
                raise
            except (OSError, urllib.error.URLError) as error:
                record.update({"status": "download_failed", "reason": str(error)})
        records.append(record)
        print(f"{source['name']} {split}: {record['status']}", flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze legacy references and acquire isolated audit snapshots; no training")
    parser.add_argument("--offline", action="store_true", help="Reuse cached external sources without network access")
    parser.add_argument("--local-vithsd", type=Path, help="Authorized downloaded files inside the journal workspace")
    args = parser.parse_args()
    config_path = ROOT / "configs/audit_sources.json"
    config = read_json(config_path)
    legacy = Path(config["legacy_root"]).resolve()
    if ROOT.is_relative_to(legacy) or legacy.is_relative_to(ROOT):
        raise ValueError("Legacy and journal roots must be separate")
    baseline, records = clone_baseline(legacy)
    baseline["local_date"] = config["local_date"]
    write_json(ROOT / "audits/baseline_manifest.json", baseline)
    manifest_path = ROOT / "audits/source_manifest.json"
    previous = {(item["dataset"], item["split"]): item for item in
                (read_json(manifest_path)["snapshots"] if manifest_path.exists() else [])}
    for source in config["datasets"]:
        local_directory = args.local_vithsd if source["name"] == "vithsd" else None
        if local_directory is not None:
            local_directory = within(ROOT, local_directory)
        records.extend(acquire_dataset(source, previous, args.offline, local_directory))
    write_json(ROOT / "audits/source_manifest.json", {
        "local_date": config["local_date"], "config_sha256": sha256(config_path),
        "scope": "Audit-only snapshots; training views and final evaluation protocol are not approved",
        "snapshots": records,
    })
    print("Preparation complete; no training or new test inference performed.", flush=True)


if __name__ == "__main__":
    main()
