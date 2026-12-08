"""Versioned simple baselines; read frozen native views and dedicated caches."""
from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel

from src.train import Tensors
from src.vicorpreviews_data import read_native_views
from tools.audit_common import ROOT, read_json, sha256, within

ARMS = {
    "phobert_linear": ("vinai/phobert-base", "c1e37c5c86f918761049cef6fa216b4779d0d01d", "model_text"),
    "visobert_linear": ("uitnlp/visobert", "196a62afad9cbe4f52a54aabad828b13f0eec59a", "text"),
}
REFERENCE = "experiments/vicorpreviews_native_v1/resolved_configs/m0.json"


class LinearBaseline(nn.Module):
    def __init__(self, config, encoder=None):
        super().__init__()
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(
            config["model_name"], revision=config["model_revision"],
            local_files_only=True, use_safetensors=False)
        if config.get("gradient_checkpointing") and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.dropout = nn.Dropout(config["dropout"])
        self.classifier = nn.Linear(self.encoder.config.hidden_size, 3)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return {"main": self.classifier(self.dropout(pooled))}


def validate_config(config):
    arm = config.get("baseline_arm")
    if (arm not in ARMS or config["test_evaluation_allowed"] or config["max_length"] != 256
            or config["target_loss_weight"] != 0 or config["span_loss_weight"] != 0
            or config["variants"] != ["mean_linear"] or config["reference_config"] != REFERENCE
            or (config["model_name"], config["model_revision"], config["text_field"]) != ARMS[arm]):
        raise ValueError("Baseline scope/configuration mismatch")
    base = read_json(ROOT / REFERENCE)
    for key in ("encoder_lr", "head_lr", "weight_decay", "warmup_ratio", "dropout", "rdrop_alpha",
                "cb_beta", "drw_start_epoch", "batch_size", "grad_accum", "eval_batch_size",
                "mixed_precision", "gradient_checkpointing", "seeds", "selection_metric"):
        if config[key] != base[key]:
            raise ValueError(f"Frozen baseline recipe changed: {key}")
    if config["epochs"] not in (1, 5):
        raise ValueError("Only the declared smoke/full epoch budget is allowed")


def load_data(config):
    validate_config(config)
    native = dict(read_json(ROOT / REFERENCE), train_limit=config["train_limit"], dev_limit=config["dev_limit"])
    views, fingerprints, _ = read_native_views(native)
    path = within(ROOT / "data/processed/native_baselines_v1", ROOT / config["baseline_bundle"])
    if sha256(path) != config["baseline_bundle_sha256"]:
        raise ValueError("Baseline bundle changed")
    bundle = read_json(path)
    if bundle["test_loaded"] or set(bundle["tensors"]) != {"train", "dev"}:
        raise ValueError("Only train/dev tensors are permitted")
    datasets, audits = {}, {}
    for split, rows in views.items():
        entry = bundle["tensors"][split]
        tensor_path = within(path.parent, ROOT / entry["path"])
        if sha256(tensor_path) != entry["sha256"]:
            raise ValueError("Baseline tensors changed")
        full = torch.load(tensor_path, map_location="cpu", weights_only=True)
        if set(full) != {"input_ids", "attention_mask", "main_labels"}:
            raise ValueError("Unexpected baseline tensor fields")
        lookup = {r: i for i, r in enumerate(bundle["row_ids"][split])}
        if len(lookup) != len(bundle["row_ids"][split]):
            raise ValueError("Duplicate saved row IDs")
        indices = [lookup[r["row_id"]] for r in rows]
        selected = {k: v[indices] for k, v in full.items()}
        if (selected["input_ids"].shape != (len(rows), 256)
                or selected["attention_mask"].shape != selected["input_ids"].shape
                or selected["main_labels"].tolist() != [r["main_label"] for r in rows]
                or not all(v.dtype == torch.long for v in selected.values())):
            raise ValueError("Baseline data alignment mismatch")
        datasets[split] = Tensors(selected)
        audits[split] = {"rows": len(rows), "tensor_sha256": entry["sha256"],
                         "subset_fingerprint": fingerprints[split], "test_loaded": False}
    return views, fingerprints, datasets, audits
