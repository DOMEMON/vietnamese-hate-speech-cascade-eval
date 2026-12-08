"""Train-only masking and isolated, checksum-verified TAPT inputs."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import torch

from src.train import Tensors, stable_subset
from tools.audit_common import ROOT, read_json, sha256, within

MASTER = ROOT / "configs/tapt_v1.json"
FILES = ("configs/tapt_v1.json", "protocols/13_train_only_tapt_v1_20261028.md",
         "src/tapt.py", "src/train_tapt.py", "tools/run_tapt_v1.py", "tests/test_tapt.py",
         "src/native_baselines.py", "src/train_native_baselines.py", "src/model.py",
         "src/train.py", "src/train_full.py", "src/vicorpreviews_data.py", "tools/audit_common.py")


def code_hashes():
    return {name: sha256(ROOT / name) for name in FILES}


def validate_master(config):
    expected = {"seeds": [42, 2024, 3407], "mlm_epochs": 3, "mlm_lr": 1e-5,
                "mlm_probability": .15, "max_full_jobs": 9, "max_worker_seconds": 172800,
                "data_dir": "data/processed/tapt_v1", "output_dir": "experiments/tapt_v1",
                "smoke_output_dir": "experiments/tapt_smoke_v1", "test_evaluation_allowed": False,
                "reference_config": "experiments/native_baselines_v1/resolved_configs/phobert_linear.json"}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("TAPT scope differs from declared protocol")


@lru_cache(maxsize=4)
def replacement_vocabulary(vocab_size, special_ids):
    return torch.tensor([i for i in range(vocab_size) if i not in special_ids], dtype=torch.long)


def mask_tokens(ids, attention, row_ids, seed, epoch, vocab_size, special_ids, mask_id, probability=.15):
    """Independent per-row generators keep masks stable across resume and batching."""
    if ids.shape != attention.shape or len(row_ids) != len(ids) or ids.device.type != "cpu":
        raise ValueError("Masking expects aligned CPU token batches")
    eligible = attention.bool().clone()
    for token in special_ids:
        eligible &= ids.ne(token)
    if not eligible.any(1).all():
        raise ValueError("Example has no eligible non-special text token")
    allowed = replacement_vocabulary(vocab_size, tuple(sorted(special_ids)))
    masked, labels = ids.clone(), torch.full_like(ids, -100)
    for i, row_id in enumerate(row_ids):
        key = int.from_bytes(hashlib.sha256(f"{seed}:{epoch}:{row_id}".encode()).digest()[:8], "little")
        generator = torch.Generator().manual_seed(key)
        selected = torch.rand(ids.shape[1], generator=generator).lt(probability) & eligible[i]
        if not selected.any():
            choices = eligible[i].nonzero().flatten()
            selected[choices[torch.randint(len(choices), (1,), generator=generator)]] = True
        labels[i, selected] = ids[i, selected]
        choice = torch.rand(ids.shape[1], generator=generator)
        masked[i, selected & choice.lt(.8)] = mask_id
        random_slots = selected & choice.ge(.8) & choice.lt(.9)
        masked[i, random_slots] = allowed[torch.randint(len(allowed), (int(random_slots.sum()),), generator=generator)]
    return masked, labels


def manifest(config, stage="classifier"):
    validate_master(config)
    filename = "mlm_bundle.json" if stage == "mlm" else "bundle.json"
    path = within(ROOT / "data/processed/tapt_v1", ROOT / config["data_dir"] / filename)
    data = read_json(path)
    expected = {"mlm_train"} if stage == "mlm" else {"train", "dev", "mlm_train"}
    if data["test_loaded"] or set(data["splits"]) != expected:
        raise ValueError("Only cloned train/dev and unlabeled train inputs are allowed")
    return data


def load_inputs(config, stage, smoke=False):
    bundle = manifest(config, stage)
    names = ["mlm_train"] if stage == "mlm" else ["train", "dev"]
    if stage not in ("mlm", "classifier"):
        raise ValueError("Unknown training stage")
    datasets, views = {}, {}
    for name in names:
        entry = bundle["splits"][name]
        path = within(ROOT / config["data_dir"], ROOT / entry["path"])
        if sha256(path) != entry["sha256"]:
            raise ValueError("Cloned tensor checksum mismatch")
        values = torch.load(path, map_location="cpu", weights_only=True)
        expected = {"input_ids", "attention_mask"} | (set() if stage == "mlm" else {"main_labels"})
        if set(values) != expected or any(v.dtype != torch.long for v in values.values()):
            raise ValueError("Unexpected tensor fields or labels in MLM data")
        rows = entry["rows"]
        if (len(rows) != len(values["input_ids"]) or values["input_ids"].shape[1] != 256
                or values["attention_mask"].shape != values["input_ids"].shape
                or len({r["row_id"] for r in rows}) != len(rows)):
            raise ValueError("Cloned input/row alignment mismatch")
        split = "train" if name == "mlm_train" else name
        if any(not r["row_id"].startswith(f"vicorpreviews/{split}:") for r in rows):
            raise ValueError("Unexpected row provenance")
        if stage == "classifier" and values["main_labels"].tolist() != [r["main_label"] for r in rows]:
            raise ValueError("Classifier label alignment mismatch")
        if smoke:
            # MLM subset selection uses row IDs only, never classification labels.
            limit = config["smoke_train_rows" if split == "train" else "smoke_dev_rows"]
            selected = stable_subset(rows, limit, 1709, stage == "classifier")
            lookup = {r["row_id"]: i for i, r in enumerate(rows)}
            indices = [lookup[r["row_id"]] for r in selected]
            values, rows = {k: v[indices] for k, v in values.items()}, selected
        if stage == "mlm":
            if any(set(r) != {"row_id"} for r in rows):
                raise ValueError("MLM row metadata must not contain labels or annotations")
            values["row_index"] = torch.arange(len(rows))
        datasets[split] = Tensors(values)
        views[split] = rows
    return datasets, views, bundle


def transfer_encoder(encoder, state):
    result = encoder.load_state_dict(state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) - {"pooler.dense.weight", "pooler.dense.bias"}:
        raise ValueError(f"Encoder transfer mismatch: {result}")
    return result.missing_keys


def row_fingerprint(rows):
    return hashlib.sha256(json.dumps([r["row_id"] for r in rows]).encode()).hexdigest()
