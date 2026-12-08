"""Train-only annotation controls and a verified loader for isolated tensor copies."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import torch

from tools.audit_common import ROOT, read_json, sha256, within
from .train import Tensors

CONTROL_FILES = ("src/content_data.py", "src/train_content.py")


def change_annotations(tensors, arm, seed, split="train"):
    if split != "train" or arm not in {"bridge", "tperm", "srand"}:
        raise ValueError("Only declared train-only annotation controls are allowed")
    result = {key: value.clone() for key, value in tensors.items()}
    target = tensors["target_labels"].numpy()
    span = tensors["span_labels"].numpy()
    main = tensors["main_labels"].numpy()
    if not np.isin(target, [-100, 0, 1, 2, 3]).all() or not np.isin(span, [-100, 0, 1]).all():
        raise ValueError("Unknown annotation states")
    rng = np.random.default_rng(seed)
    stats = {"arm": arm, "intervention_seed": seed, "rows": len(main), "strata": []}
    if arm == "tperm":
        groups = defaultdict(list)
        for index, label in enumerate(main):
            groups[(int(label), tuple(bool(value) for value in target[index] != -100))].append(index)
        for (label, available), indices in sorted(groups.items()):
            if not any(available):
                continue
            donors = rng.permutation(indices)
            result["target_labels"][indices] = tensors["target_labels"][donors.tolist()]
            stats["strata"].append({"main_class": label, "availability": list(available), "rows": len(indices),
                                    "same_donor_row": int(np.equal(indices, donors).sum()),
                                    "distinct_vectors": len({tuple(target[i]) for i in indices})})
    elif arm == "srand":
        for index, values in enumerate(span):
            valid = np.flatnonzero(values != -100)
            positives = int((values == 1).sum())
            if 0 < positives < len(valid):
                result["span_labels"][index, valid.tolist()] = 0
                selected = rng.choice(valid, size=positives, replace=False)
                result["span_labels"][index, selected.tolist()] = 1
    validate_control(tensors, result, arm)
    changed_target = result["target_labels"].ne(tensors["target_labels"]).any(1)
    changed_span = result["span_labels"].ne(tensors["span_labels"]).any(1)
    stats.update(target_changed_rows=int(changed_target.sum()), span_changed_rows=int(changed_span.sum()),
                 positive_span_tokens=int(result["span_labels"].eq(1).sum()),
                 original_positive_tokens_retained=int((result["span_labels"].eq(1) & tensors["span_labels"].eq(1)).sum()),
                 span_missing_rows=int(tensors["span_labels"].eq(-100).all(1).sum()),
                 span_all_negative_rows=int((tensors["span_labels"].ne(-100).any(1) & ~tensors["span_labels"].eq(1).any(1)).sum()),
                 span_all_positive_rows=int((tensors["span_labels"].eq(1).any(1) & ~tensors["span_labels"].eq(0).any(1)).sum()),
                 by_class={str(label): {"rows": int((main == label).sum()),
                     "target_changed_rows": int(changed_target[main == label].sum()),
                     "span_changed_rows": int(changed_span[main == label].sum())} for label in range(3)})
    return result, stats


def validate_control(original, controlled, arm):
    if original.keys() != controlled.keys():
        raise ValueError("Tensor fields changed")
    allowed = {"target_labels"} if arm == "tperm" else {"span_labels"} if arm == "srand" else set()
    for key in original:
        if original[key].shape != controlled[key].shape or original[key].dtype != controlled[key].dtype:
            raise ValueError("Tensor schema changed")
        if key not in allowed and not torch.equal(original[key], controlled[key]):
            raise ValueError(f"Unauthorized tensor change: {key}")
    for key in ("target_labels", "span_labels"):
        if not torch.equal(original[key].eq(-100), controlled[key].eq(-100)):
            raise ValueError("Annotation availability changed")
    if not torch.equal(original["span_labels"].eq(1).sum(1), controlled["span_labels"].eq(1).sum(1)):
        raise ValueError("Per-row positive span counts changed")
    for label in range(3):
        select = original["main_labels"].eq(label)
        vectors = lambda values: Counter(tuple(row) for row in values[select].tolist())
        if vectors(original["target_labels"]) != vectors(controlled["target_labels"]):
            raise ValueError("Class-conditional target vector counts changed")


def bundle_for(config):
    if config.get("test_evaluation_allowed") or config.get("content_arm") not in {"bridge", "tperm", "srand"}:
        raise ValueError("Invalid content-control configuration")
    path = within(ROOT / "data/processed/content_controls_v1", ROOT / config["content_bundle"])
    if sha256(path) != config["content_bundle_sha256"]:
        raise ValueError("Content bundle manifest changed")
    bundle = read_json(path)
    if bundle["test_loaded"] or bundle["split_names"] != ["train", "dev", "targets_dev", "spans_dev"]:
        raise ValueError("Protected split cannot enter content controls")
    return bundle


def load_control_views(views, fingerprints, config):
    bundle = bundle_for(config)
    if set(views) != set(bundle["split_names"]):
        raise ValueError("Unexpected dataset views")
    datasets, audits = {}, {}
    for name, rows in views.items():
        entry = bundle["tensors"][config["content_arm"] if name == "train" else "bridge"][name]
        path = within(ROOT / "data/processed/content_controls_v1", ROOT / entry["path"])
        if sha256(path) != entry["sha256"]:
            raise ValueError("Isolated tensor copy changed")
        values = torch.load(path, map_location="cpu", weights_only=True)
        lookup = {row_id: index for index, row_id in enumerate(bundle["row_ids"][name])}
        if len(lookup) != len(bundle["row_ids"][name]) or len({r["row_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate row identifiers")
        indices = [lookup[row["row_id"]] for row in rows]
        values = {key: value[indices] for key, value in values.items()}
        if values["main_labels"].tolist() != [row["main_label"] for row in rows]:
            raise ValueError("Tensor/main-label alignment mismatch")
        datasets[name] = Tensors(values)
        audits[name] = {"rows": len(rows), "source_tensor_sha256": entry["sha256"],
                        "target_annotation_rows": int(values["target_labels"][:, 0].ge(0).sum()),
                        "positive_span_tokens": int(values["span_labels"].eq(1).sum()),
                        "span_aligned_rows": int(values["span_labels"].ne(-100).any(1).sum()),
                        "control_applied": config["content_arm"] if name == "train" else "none",
                        "source_alignment_audit": bundle["alignment"][name],
                        "subset_fingerprint": fingerprints[name], "test_loaded": False}
    return datasets, audits
