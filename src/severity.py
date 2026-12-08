"""Versioned native severity controls using the pinned official CORN loss."""
from __future__ import annotations

import hashlib
import importlib.metadata
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from coral_pytorch.losses import corn_loss
from torch import nn
from transformers import AutoModel

from src.reference_calibration import code_hashes as g1_code_hashes, environment as g1_environment
from src.reference_calibration import load_inputs as load_cloned_inputs
from src.train_native_baselines import model_fingerprint
from tools.audit_common import ROOT, read_json, sha256, within

MASTER = ROOT / "configs/severity_v1.json"
OWN = ("src/severity.py", "src/train_severity.py", "tools/run_severity.py", "tests/test_severity.py")
WHEEL_SHA256 = "79912119327d1f341fe01e1753b11c34c1b81ca8fff747884f3e9edd4c9653cd"


def environment():
    return dict(g1_environment(), **{"coral-pytorch": importlib.metadata.version("coral-pytorch")})


def code_hashes():
    paths = sorted(set((*g1_code_hashes(), *OWN)))
    result = {p: sha256(ROOT / p) for p in paths}
    import coral_pytorch.losses
    package = Path(coral_pytorch.losses.__file__).parent
    for name in ("__init__.py", "losses.py", "dataset.py", "layers.py"):
        result[str(package/name)] = sha256(package/name)
    return result


def master_config():
    c = read_json(MASTER)
    if (c["arms"] != ["flat_ce", "corn"] or c["seeds"] != [42, 2024, 3407]
            or c["epochs"] != 5 or c["max_full_runs"] != 6 or c["max_worker_seconds"] != 129600
            or c["max_attempt_seconds"] != 28800 or c["max_smoke_worker_seconds"] != 600
            or c["test_evaluation_allowed"] or c["decoder"] != "joint_probability_argmax"
            or c["attention_implementation"] != "eager" or not c["strict_deterministic_algorithms"]
            or c["data_dir"] != "data/processed/severity_v1"
            or c["output_dir"] != "experiments/severity_v1"
            or c["smoke_output_dir"] != "experiments/severity_smoke_v1"
            or (c["smoke_epochs"], c["smoke_train_rows"], c["smoke_dev_rows"]) != (1, 32, 12)
            or c["library_version"] != "1.4.0" or c["library_wheel_sha256"] != WHEEL_SHA256):
        raise ValueError("Outside the bounded G2 protocol")
    return c


def resolved(c, smoke=False):
    base = read_json(ROOT / c["reference_config"])
    base.update(epochs=1 if smoke else 5, rdrop_alpha=0., class_balanced=False)
    return base


def run_folder(c, arm, seed, smoke=False, probe="primary"):
    if arm not in c["arms"] or seed not in c["seeds"] or probe not in ("primary", "repeat", "recovery"):
        raise ValueError("Unknown G2 run")
    if not smoke and probe != "primary":
        raise ValueError("Probe replicas are smoke-only")
    root = ROOT / c["smoke_output_dir" if smoke else "output_dir"]
    return within(root, root / f"{arm}_seed{seed}{'' if probe == 'primary' else '_' + probe}")


def offline_env():
    return dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1", PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")


def configure_runtime(seed, require_cuda=True):
    if require_cuda and (not torch.cuda.is_available() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"):
        raise RuntimeError("CUDA and declared CUBLAS workspace required")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def runtime_manifest(model):
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    return {"gpu": torch.cuda.get_device_name(), "driver": driver, "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "attention_implementation": model.encoder.config._attn_implementation,
        "strict_deterministic": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "cpu_threads": torch.get_num_threads(), "environment": environment()}


class SeverityModel(nn.Module):
    def __init__(self, base, arm, seed, encoder=None):
        super().__init__()
        if arm not in ("flat_ce", "corn"):
            raise ValueError("Unknown severity arm")
        self.arm = arm
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(
            base["model_name"], revision=base["model_revision"], local_files_only=True,
            use_safetensors=False, attn_implementation="eager")
        if base.get("gradient_checkpointing") and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.dropout = nn.Dropout(base["dropout"])
        # CPU-only head initialization must not perturb training CPU or CUDA RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 3571)
            self.classifier = nn.Linear(self.encoder.config.hidden_size, 3 if arm == "flat_ce" else 2)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        logits = self.classifier(self.dropout(pooled))
        if self.arm == "flat_ce":
            return {"main": logits}
        return {"main": joint_log_probabilities(logits), "ordinal": logits}


def joint_log_probabilities(logits):
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError("Two conditional logits required")
    z = logits.float()
    log_a = F.logsigmoid(z[:, 0])
    return torch.stack((F.logsigmoid(-z[:, 0]), log_a + F.logsigmoid(-z[:, 1]),
                        log_a + F.logsigmoid(z[:, 1])), dim=1)


def objective(output, labels, arm):
    if labels.ndim != 1 or not labels.numel() or not torch.isin(labels, labels.new_tensor([0, 1, 2])).all():
        raise ValueError("Native three-class labels required")
    if arm == "flat_ce":
        return F.cross_entropy(output["main"].float(), labels)
    if arm != "corn":
        raise ValueError("Unknown objective")
    return corn_loss(output["ordinal"].float(), labels, num_classes=3)


def denominator(labels, arm):
    return len(labels) + (int(labels.gt(0).sum()) if arm == "corn" else 0)


def sample_order(size, seed, epoch):
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed + 1000003 * epoch)).tolist()


def group_denominator(labels, order, micro_index, batch_size, accumulation, arm):
    group_start = micro_index // accumulation * accumulation
    chosen = order[group_start * batch_size:(group_start + accumulation) * batch_size]
    return denominator(labels[chosen], arm)


def initialization(model, views, seed):
    ids = [views["train"][i]["row_id"] for i in sample_order(len(views["train"]), seed, 1)[:64]]
    return {"initial_encoder_sha256": model_fingerprint(model.encoder),
            "initial_head_sha256": model_fingerprint(model.classifier),
            "initial_model_sha256": model_fingerprint(model),
            "head_parameters": sum(p.numel() for p in model.classifier.parameters()),
            "parameters": sum(p.numel() for p in model.parameters()),
            "first64_train_order_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest().upper()}


def verify_lock(c, inputs=True):
    lock = read_json(ROOT / c["output_dir"] / "suite_lock.json")
    if (lock["master"] != c or lock["code_sha256"] != code_hashes()
            or lock["environment"] != environment() or lock["test_loaded"]):
        raise ValueError("G2 locked scope/code/environment changed")
    if inputs:
        for path, expected in lock["input_sha256"].items():
            if sha256(Path(path)) != expected:
                raise ValueError(f"G2 source/clone changed: {path}")
    return lock


def load_inputs(c, smoke=False):
    # Reuse the audited train/dev-only reader against this suite's independent clone.
    return load_cloned_inputs(c, smoke)
