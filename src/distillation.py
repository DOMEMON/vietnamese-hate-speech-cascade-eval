"""One bounded output-KD experiment; inherited benchmark files stay immutable."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from src.full_data_benchmark import (build_model, class_weights, configure_runtime,
    code_hashes as parent_code_hashes, environment, group_counts, initialization,
    master_config as parent_config, objective as reference_objective,
    resolved as parent_resolved, runtime_manifest, sample_order, verify_lock as parent_lock)
from src.reference_calibration import load_inputs as clone_inputs, validate_values
from src.severity import offline_env
from src.train import Tensors, stable_subset
from tools.audit_common import ROOT, read_json, sha256, within

MASTER = ROOT / "configs/distillation_v1.json"
OWN = ("src/distillation.py", "src/train_distillation.py", "src/train_distillation_cache.py",
       "tools/run_distillation.py", "tests/test_distillation.py")
TEACHERS = ["phobert_linear", "xlmr_large_linear"]


def master_config():
    c = read_json(MASTER)
    if (c["seeds"] != [42, 2024, 3407] or c["epochs"] != 5
            or c["max_full_runs"] != 3 or c["max_worker_seconds"] != 64800
            or c["max_attempt_seconds"] != 21600 or c["max_smoke_worker_seconds"] != 3600
            or (c["smoke_epochs"], c["smoke_train_rows"], c["smoke_dev_rows"]) != (1, 32, 12)
            or c["temperature"] != 2. or c["kd_weight"] != .5
            or c["teacher_arms"] != TEACHERS or c["teacher_weights"] != [.5, .5]
            or c["teacher_rule"] != "softmax(log(mean(softmax(logits_at_T1)))/T)"
            or c["test_evaluation_allowed"] or c["parameter_search_allowed"]
            or c["data_dir"] != "data/processed/distillation_v1"
            or c["output_dir"] != "experiments/distillation_v1"
            or c["smoke_output_dir"] != "experiments/distillation_smoke_v1"):
        raise ValueError("Outside fixed distillation feasibility scope")
    return c


def code_hashes():
    return dict(parent_code_hashes(), **{p: sha256(ROOT / p) for p in OWN})


def resolved(c, smoke=False):
    b = parent_resolved(parent_config(), "phobert_linear", smoke)
    b.update(data_dir=c["data_dir"], output_dir=c["output_dir"],
             smoke_output_dir=c["smoke_output_dir"], protocol_id=c["protocol_id"])
    return b


def run_folder(c, seed, smoke=False, probe="primary"):
    if seed not in c["seeds"] or probe not in ("primary", "repeat", "recovery", "zero_kd"):
        raise ValueError("Unknown KD identity")
    if not smoke and probe != "primary":
        raise ValueError("Technical probes are smoke-only")
    root = ROOT / c["smoke_output_dir" if smoke else "output_dir"]
    return within(root, root / f"student_kd_seed{seed}{'' if probe == 'primary' else '_' + probe}")


def cache_folder(c, arm, seed, smoke=False):
    if arm not in TEACHERS or seed not in c["seeds"] or (smoke and seed != 42):
        raise ValueError("Unknown teacher cache identity")
    root = ROOT / c["data_dir"] / ("smoke_teacher_cache" if smoke else "teacher_cache")
    return within(root, root / f"{arm}_seed{seed}")


def verify_lock(c, inputs=True):
    lock = read_json(ROOT / c["output_dir"] / "suite_lock.json")
    if (lock["master"] != c or lock["code_sha256"] != code_hashes()
            or lock["environment"] != environment() or lock["test_loaded"]):
        raise ValueError("KD frozen scope/code/environment changed")
    if inputs:
        for path, expected in lock["input_sha256"].items():
            if sha256(Path(path)) != expected:
                raise ValueError(f"Frozen distillation input changed: {path}")
    return lock


def train_inputs(c, arm, smoke=False):
    """Teacher reader opens only the train clone, never dev or test tensors."""
    family = "xlmr" if arm == "xlmr_large_linear" else "phobert"
    if arm not in TEACHERS:
        raise ValueError("Unknown teacher")
    bundle = read_json(ROOT / c["data_dir"] / family / "bundle.json")
    if bundle["test_loaded"] or set(bundle["splits"]) != {"train", "dev"}:
        raise ValueError("Unexpected data scope")
    entry = bundle["splits"]["train"]
    path = within(ROOT / c["data_dir"], ROOT / entry["path"])
    if sha256(path) != entry["sha256"]:
        raise ValueError("Train clone changed")
    values = torch.load(path, map_location="cpu", weights_only=True)
    rows = entry["rows"]
    validate_values(values, rows)
    if smoke:
        chosen = stable_subset(rows, c["smoke_train_rows"], 1709, True)
        lookup = {r["row_id"]: i for i, r in enumerate(rows)}
        indices = [lookup[r["row_id"]] for r in chosen]
        values, rows = {k: v[indices] for k, v in values.items()}, chosen
    return rows, Tensors(values)


def cache_identity(c, arm, seed, smoke):
    lock = verify_lock(c, inputs=False)
    return {"master_sha256": sha256(MASTER),
        "lock_sha256": sha256(ROOT / c["output_dir"] / "suite_lock.json"),
        "code_sha256": code_hashes(), "arm": arm, "seed": seed,
        "smoke_only": smoke, "split": "train", "test_loaded": False,
        "teacher": lock["teachers"][str(seed)][arm]}


def validate_cache(c, arm, seed, smoke=False):
    folder = cache_folder(c, arm, seed, smoke)
    receipt = read_json(folder / "receipt.json")
    expected = cache_identity(c, arm, seed, smoke)
    if receipt["identity"] != expected or sha256(folder / "train_logits.pt") != receipt["sha256"]:
        raise ValueError("Teacher cache provenance/hash changed")
    payload = torch.load(folder / "train_logits.pt", map_location="cpu", weights_only=True)
    rows, _ = train_inputs(c, arm, smoke)
    if (payload["identity"] != expected or payload["rows"] != rows
            or payload["logits"].shape != (len(rows), 3)
            or payload["logits"].dtype != torch.float32
            or not torch.isfinite(payload["logits"]).all() or receipt["rows"] != len(rows)):
        raise ValueError("Teacher cache row/logit alignment differs")
    return payload


def combine_teacher_logits(first, second, temperature):
    if (temperature <= 0 or not math.isfinite(temperature) or first.shape != second.shape
            or first.ndim != 2 or first.shape[1] != 3
            or not torch.isfinite(first).all() or not torch.isfinite(second).all()):
        raise ValueError("Invalid teacher logits/temperature")
    log_mean = torch.logaddexp(first.float().log_softmax(-1), second.float().log_softmax(-1)) - math.log(2.)
    return (log_mean / temperature).log_softmax(-1).detach()


def student_inputs(c, seed, smoke=False):
    views, datasets = clone_inputs(dict(c, data_dir=c["data_dir"] + "/phobert"), smoke)
    caches = [validate_cache(c, arm, seed, smoke) for arm in TEACHERS]
    if any(p["rows"] != views["train"] for p in caches):
        raise ValueError("Teacher/student row order or native labels differ")
    datasets["train"].values["teacher_log_probs"] = combine_teacher_logits(
        caches[0]["logits"], caches[1]["logits"], c["temperature"])
    return views, datasets


def objective(first, second, labels, weights, group_weight_sum, group_count,
              teacher_log_probs, temperature=2., kd_weight=.5, rdrop_alpha=1.):
    base = reference_objective(first, second, labels, weights, group_weight_sum, group_count, rdrop_alpha)
    if kd_weight == 0:
        return base
    if (kd_weight < 0 or not math.isfinite(kd_weight) or temperature <= 0
            or not math.isfinite(temperature) or teacher_log_probs.shape != (len(labels), 3)
            or not torch.isfinite(teacher_log_probs).all()
            or not torch.allclose(teacher_log_probs.float().logsumexp(-1),
                                  torch.zeros(len(labels), device=labels.device), atol=1e-5)):
        raise ValueError("Invalid detached teacher distribution or KD settings")
    target = teacher_log_probs.detach().float()
    kd = .5 * sum(F.kl_div((out["main"].float() / temperature).log_softmax(-1),
                           target, reduction="sum", log_target=True) for out in (first, second))
    return base + kd_weight * temperature**2 * kd / group_count


def check_reference_initialization(c, seed, metadata, smoke=False):
    source = ROOT / parent_config()["smoke_output_dir" if smoke else "output_dir"] / f"phobert_linear_seed{seed}"
    old = read_json(source / "metadata.json")
    expected_base = parent_resolved(parent_config(), "phobert_linear", smoke)
    b = dict(metadata["config"])
    for key in ("data_dir", "output_dir", "smoke_output_dir", "protocol_id"):
        b[key] = expected_base[key]
    if b != expected_base or old["config"] != expected_base:
        raise ValueError("Non-KD student recipe differs from baseline")
    for key in ("initial_encoder_sha256", "initial_model_sha256", "initial_rng_sha256",
                "first64_train_order_sha256", "rows", "runtime", "class_counts_train_only",
                "updates_per_epoch"):
        if metadata[key] != old[key]:
            raise ValueError(f"Paired baseline initialization/runtime mismatch: {key}")
