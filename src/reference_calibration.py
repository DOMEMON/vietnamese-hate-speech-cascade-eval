"""Finite G1 scope, cloned train/dev input contract and stopping policy."""
from __future__ import annotations

import importlib.metadata
import math
from pathlib import Path

import torch

from src.train import Tensors, stable_subset
from src.train_native_baselines import CODE_FILES as BASE_CODE_FILES
from tools.audit_common import ROOT, read_json, sha256, within

MASTER = ROOT / "configs/reference_calibration_v1.json"
ARMS = {
    "a0": {"epochs": 5, "patience": None, "rdrop_alpha": 1.0, "class_balanced": True},
    "a1": {"epochs": 15, "patience": 3, "rdrop_alpha": 1.0, "class_balanced": True},
    "a2": {"epochs": 15, "patience": 3, "rdrop_alpha": 0.0, "class_balanced": False},
}
OWN = ("src/reference_calibration.py", "src/train_reference_calibration.py",
       "tools/run_reference_calibration.py", "tests/test_reference_calibration.py",
       "tools/analyze_aux_ablation.py", "tools/prepare_content_controls.py")
PACKAGES = ("torch", "transformers", "numpy", "tokenizers", "scikit-learn", "pyvi")


def code_hashes():
    return {p: sha256(ROOT / p) for p in sorted(set((*BASE_CODE_FILES, *OWN)))}


def environment():
    return {p: importlib.metadata.version(p) for p in PACKAGES}


def master_config():
    c = read_json(MASTER)
    if (c["arms"] != ARMS or c["seeds"] != [42, 2024, 3407]
            or c["max_full_runs"] != 9 or c["max_worker_seconds"] != 259200
            or c["max_attempt_seconds"] != 36000 or c["test_evaluation_allowed"]
            or c["data_dir"] != "data/processed/reference_calibration_v1"
            or c["output_dir"] != "experiments/reference_calibration_v1"
            or c["smoke_output_dir"] != "experiments/reference_calibration_smoke_v1"
            or c["reference_config"] != "experiments/native_baselines_v1/resolved_configs/phobert_linear.json"
            or (c["smoke_train_rows"], c["smoke_dev_rows"], c["smoke_epochs"]) != (32, 12, 4)):
        raise ValueError("Outside the finite G1 protocol")
    return c


def resolved(c, arm, smoke=False):
    base = read_json(ROOT / c["reference_config"])
    base.update(c["arms"][arm])
    if smoke:
        base["epochs"] = c["smoke_epochs"]
    return base


def run_folder(c, arm, seed, smoke=False, recovery=False):
    root = ROOT / c["smoke_output_dir" if smoke else "output_dir"]
    return within(root, root / f"{arm}_seed{seed}{'_recovery' if recovery else ''}")


def stopping(history, patience):
    if not history:
        return False
    scores = [r["primary_dev"]["macro_f1"] for r in history]
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("Nonfinite selection metric")
    if patience is None:
        return False
    best_index = max(range(len(scores)), key=scores.__getitem__)
    return len(scores) - best_index - 1 >= patience


def class_weights(base, counts, epoch, device):
    if not base["class_balanced"] or epoch < base["drw_start_epoch"]:
        return None
    beta = base["cb_beta"]
    w = (1 - beta) / (1 - beta ** counts.clamp_min(1))
    return (w / w.mean()).to(device)


def verify_lock(c, inputs=True):
    lock = read_json(ROOT / c["output_dir"] / "suite_lock.json")
    if (lock["master"] != c or lock["code_sha256"] != code_hashes()
            or lock["environment"] != environment() or lock["test_loaded"]):
        raise ValueError("G1 runtime/scope lock changed")
    if inputs:
        for path, expected in lock["input_sha256"].items():
            if sha256(Path(path)) != expected:
                raise ValueError(f"Frozen source/clone changed: {path}")
    return lock


def validate_values(values, rows):
    if (set(values) != {"input_ids", "attention_mask", "main_labels"}
            or values["input_ids"].shape != (len(rows), 256)
            or values["attention_mask"].shape != values["input_ids"].shape
            or any(v.dtype != torch.long for v in values.values())
            or values["main_labels"].tolist() != [r["main_label"] for r in rows]
            or len({r["row_id"] for r in rows}) != len(rows)):
        raise ValueError("Cloned row/tensor alignment mismatch")


def load_inputs(c, smoke=False):
    bundle = read_json(ROOT / c["data_dir"] / "bundle.json")
    if bundle["test_loaded"] or set(bundle["splits"]) != {"train", "dev"}:
        raise ValueError("Only cloned train/dev allowed")
    views, datasets = {}, {}
    for split, entry in bundle["splits"].items():
        path = within(ROOT / c["data_dir"], ROOT / entry["path"])
        if sha256(path) != entry["sha256"]:
            raise ValueError("Cloned tensor changed")
        values = torch.load(path, map_location="cpu", weights_only=True)
        rows = entry["rows"]
        validate_values(values, rows)
        if smoke:
            chosen = stable_subset(rows, c[f"smoke_{split}_rows"], 1709, True)
            lookup = {r["row_id"]: i for i, r in enumerate(rows)}
            indices = [lookup[r["row_id"]] for r in chosen]
            values, rows = {k: v[indices] for k, v in values.items()}, chosen
        views[split], datasets[split] = rows, Tensors(values)
    if {r["group_id"] for r in views["train"]} & {r["group_id"] for r in views["dev"]}:
        raise ValueError("Train/dev group leakage")
    return views, datasets
