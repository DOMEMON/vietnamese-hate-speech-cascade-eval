"""Locked full-data head/backbone benchmark, independent of historical suites."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel

from src.model import JournalPAC
from src.native_baselines import LinearBaseline
from src.reference_calibration import (class_weights, environment, load_inputs as read_clone,
    code_hashes as reference_code_hashes)
from src.severity import configure_runtime, offline_env, runtime_manifest, sample_order
from src.train_native_baselines import model_fingerprint
from tools.audit_common import ROOT, read_json, sha256, within

MASTER = ROOT / "configs/full_data_benchmark_v1.json"
ARMS = ["phobert_linear", "phobert_pac", "xlmr_large_linear"]
OWN = ("src/full_data_benchmark.py", "src/train_full_data_benchmark.py",
       "tools/run_full_data_benchmark.py", "tests/test_full_data_benchmark.py",
       "src/severity.py", "tools/run_severity.py")


def code_hashes():
    return {p: sha256(ROOT / p) for p in sorted(set((*reference_code_hashes(), *OWN)))}


def master_config():
    c = read_json(MASTER)
    if (c["arms"] != ARMS or c["seeds"] != [42, 2024, 3407]
            or c["epochs"] != 5 or c["max_full_runs"] != 9
            or c["max_worker_seconds"] != 345600 or c["max_attempt_seconds"] != 86400
            or c["max_smoke_worker_seconds"] != 3600 or c["test_evaluation_allowed"]
            or not c["protected_test_text_hashing_only"]
            or c["xlmr_revision"] != "c23d21b0620b635a76227c604d44e43a9f0ee389"
            or c["attention_implementation"] != "eager" or not c["strict_deterministic_algorithms"]
            or (c["smoke_epochs"], c["smoke_train_rows"], c["smoke_dev_rows"]) != (1, 32, 12)
            or c["output_dir"] != "experiments/full_data_benchmark_v1"
            or c["data_dir"] != "data/processed/full_data_benchmark_v1"):
        raise ValueError("Outside frozen full-data benchmark scope")
    return c


def resolved(c, arm, smoke=False):
    if arm not in ARMS:
        raise ValueError("Unknown benchmark arm")
    base = read_json(ROOT / c["reference_config"])
    base.update(epochs=1 if smoke else 5, rdrop_alpha=1., class_balanced=True,
                drw_start_epoch=1 if smoke else 4, baseline_arm=arm,
                data_dir=c["data_dir"], output_dir=c["output_dir"],
                smoke_output_dir=c["smoke_output_dir"], protocol_id=c["protocol_id"],
                variants=["pac" if arm == "phobert_pac" else "mean_linear"],
                adamw_foreach=False)
    if arm == "xlmr_large_linear":
        base.update(model_name=str(ROOT / c["model_dir"]), model_revision=c["xlmr_revision"],
                    model_origin=c["xlmr_name"], text_field="text", batch_size=1,
                    grad_accum=16, eval_batch_size=2, use_safetensors=True)
    else:
        base.update(batch_size=2, grad_accum=8, eval_batch_size=4, use_safetensors=False)
    for key in ("baseline_bundle", "baseline_bundle_sha256", "native_bundle", "native_bundle_sha256", "native_arm"):
        base.pop(key, None)
    return base


def build_model(base, arm, seed, encoder=None):
    encoder = encoder if encoder is not None else AutoModel.from_pretrained(
        base["model_name"], revision=base["model_revision"], local_files_only=True,
        use_safetensors=base["use_safetensors"], attn_implementation="eager",
        trust_remote_code=False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 3571)
        model = JournalPAC(base, "pac", encoder=encoder) if arm == "phobert_pac" else LinearBaseline(base, encoder=encoder)
    return model


def run_folder(c, arm, seed, smoke=False, probe="primary"):
    if arm not in ARMS or seed not in c["seeds"] or probe not in ("primary", "repeat", "recovery"):
        raise ValueError("Unknown benchmark identity")
    if not smoke and probe != "primary":
        raise ValueError("Probes are smoke-only")
    root = ROOT / c["smoke_output_dir" if smoke else "output_dir"]
    return within(root, root / f"{arm}_seed{seed}{'' if probe == 'primary' else '_' + probe}")


def load_inputs(c, arm, smoke=False):
    family = "xlmr" if arm == "xlmr_large_linear" else "phobert"
    return read_clone(dict(c, data_dir=c["data_dir"] + "/" + family), smoke)


def initialization(model, views, seed):
    ids = [views["train"][i]["row_id"] for i in sample_order(len(views["train"]), seed, 1)[:64]]
    return {"initial_encoder_sha256": model_fingerprint(model.encoder),
            "initial_model_sha256": model_fingerprint(model),
            "head_parameters": sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in model.encoder.parameters()),
            "parameters": sum(p.numel() for p in model.parameters()),
            "first64_train_order_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest().upper()}


def objective(first, second, labels, weights, group_weight_sum, group_count, alpha=1.):
    if (labels.ndim != 1 or not labels.numel() or not torch.isin(labels, labels.new_tensor([0, 1, 2])).all()
            or group_count < len(labels) or float(group_weight_sum) <= 0):
        raise ValueError("Invalid effective-group objective")
    a, b = first["main"].float(), second["main"].float()
    ce = .5 * (F.cross_entropy(a, labels, weight=weights, reduction="sum")
               + F.cross_entropy(b, labels, weight=weights, reduction="sum")) / group_weight_sum
    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    kl = .5 * (F.kl_div(log_a, log_b.exp(), reduction="sum")
               + F.kl_div(log_b, log_a.exp(), reduction="sum")) / group_count
    return ce + alpha * kl


def group_counts(labels, order, index, batch_size, accumulation, weights):
    start = index // accumulation * accumulation * batch_size
    gold = labels[order[start:start + batch_size * accumulation]]
    return (float(len(gold)) if weights is None else float(weights.detach().cpu()[gold].sum()), len(gold))


def verify_lock(c, inputs=True):
    lock = read_json(ROOT / c["output_dir"] / "suite_lock.json")
    if (lock["master"] != c or lock["code_sha256"] != code_hashes()
            or lock["environment"] != environment() or lock["test_loaded"]):
        raise ValueError("Benchmark scope/code/environment changed")
    if inputs:
        for path, expected in lock["input_sha256"].items():
            if sha256(Path(path)) != expected:
                raise ValueError(f"Frozen input changed: {path}")
    return lock
