"""Posthoc native auxiliary metrics on the two frozen DEV views only.

No training, cache creation, checkpoint selection, or arbitrary data paths.
Metric/projection helpers import neither torch nor transformers.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import statistics
import sys
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.alignment import encode_aligned, segmented_to_raw
from tools.audit_common import read_json, sha256, within, write_json

VERSION = "native_aux_dev_v1"
DESTINATION = ROOT / "audits" / VERSION
DATA_DIR = ROOT / "data/processed/pilot_v1"
VIEWS = {"targets_dev": 924, "spans_dev": 838}
ARMS = ("mt", "ms", "mts")
SEEDS = (42, 2024, 3407)
TARGETS = ("individual", "groups", "religion/creed", "race/ethnicity", "politics")
STATES = {0: "NORMAL_absent", 1: "CLEAN_present", 2: "OFFENSIVE_present", 3: "HATE_present"}
VITHSD_REV = "df827a3d9a4f86ab2e9b25f5e0424e9688424d5f"
VIHOS_REV = "fe31c4b304650d62bb0cb668e2fb2060fc6f98fd"
AUTHOR_SOURCES = (
    ("bakansm/ViTHSD", VITHSD_REV, "model/ViTHSD - BERT.ipynb",
     "86BFC508F459D48B351BCB7BAC761862896E4C6D3FE581920A937AFAB6D2D8A7", (14, 34, 35, 36)),
    ("phusroyal/ViHOS", VIHOS_REV, "codes/Models/PhoBERT_HOS.ipynb",
     "F591D50595E85C417D8623B98C45168D3F35F962D3E097A7FA42B70E056B8B48", (8, 13, 17)),
    ("phusroyal/ViHOS", VIHOS_REV, "codes/Models/XLMR_HOS.ipynb",
     "67871AEA9D9782843FBEC2E7F5B5453373A8AC9CB4A5A259E0F4F5F7C0DBE3F1", (8, 13, 17)),
    ("phusroyal/ViHOS", VIHOS_REV, "codes/Models/BiLSTM-CRF _HOS_.ipynb",
     "D19FE49516440BAA30F1C66BAA9797E237CC2D821949CB9C9C4F0A9DD94A3B4F", (9, 12, 29, 30, 31)),
    ("phusroyal/ViHOS", VIHOS_REV, "codes/Code to tokenize data/Tokenize by Word.ipynb",
     "C2396E1BA27FFC9F4D3869C3184935ABBC4305EB5D1F1A2E6BBA03B0BE5C6A3F", (5, 10, 14)),
    ("phusroyal/ViHOS", VIHOS_REV, "codes/Code to tokenize data/Tokenizer by Syllabel.ipynb",
     "92186E13B491D486D15325F04C94323516925C86685AC24820FCA4EA6049EF54", (5, 10, 14)),
)


def harmonic(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def target_set(states, with_level=False):
    if len(states) != 5 or any(type(s) is not int or s not in STATES for s in states):
        raise ValueError("Expected five fully observed integer target states in 0..3")
    return {(i, state) if with_level else i for i, state in enumerate(states) if state != 0}


def set_counts(gold, predicted):
    gold, predicted = set(gold), set(predicted)
    return {"tp": len(gold & predicted), "fp": len(predicted - gold), "fn": len(gold - predicted)}


def counts_prf(counts):
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": harmonic(precision, recall)}


def target_metrics(gold_rows, predicted_rows, with_level=False):
    if not gold_rows or len(gold_rows) != len(predicted_rows):
        raise ValueError("Target metrics require nonempty, equally sized row lists")
    totals = Counter(tp=0, fp=0, fn=0)
    precisions, recalls = [], []
    both_empty = 0
    for gold, predicted in zip(gold_rows, predicted_rows):
        g, p = target_set(gold, with_level), target_set(predicted, with_level)
        counts = set_counts(g, p)
        totals.update(counts)
        row = counts_prf(counts)
        precisions.append(row["precision"])
        recalls.append(row["recall"])
        both_empty += not g and not p
    precision, recall = statistics.mean(precisions), statistics.mean(recalls)
    return {"rows": len(gold_rows), "mean_example_precision": precision,
            "mean_example_recall": recall, "harmonic_of_mean_pr_f1": harmonic(precision, recall),
            "both_empty_rows": both_empty, "empty_denominator_row_pr": 0,
            "aggregate_zero_pr_extension_used": precision + recall == 0,
            "micro_positive_set_diagnostic": {**totals, **counts_prf(totals)}}


def per_target_diagnostics(gold_rows, predicted_rows):
    """Fixed four-state diagnostics with explicit rare/absent support, not native F1."""
    if not gold_rows or len(gold_rows) != len(predicted_rows):
        raise ValueError("Target diagnostics require nonempty, equally sized row lists")
    for row in [*gold_rows, *predicted_rows]:
        target_set(row)
    diagnostics = []
    for index, target in enumerate(TARGETS):
        matrix = [[0] * 4 for _ in range(4)]
        for gold, pred in zip(gold_rows, predicted_rows):
            matrix[gold[index]][pred[index]] += 1
        classes = []
        for state, name in STATES.items():
            support = sum(matrix[state])
            predicted_count = sum(row[state] for row in matrix)
            tp = matrix[state][state]
            classes.append({"state": state, "name": name, "gold_support": support,
                            "predicted_count": predicted_count,
                            **counts_prf({"tp": tp, "fp": predicted_count - tp, "fn": support - tp})})
        diagnostics.append({"target": target, "rows": len(gold_rows), "per_state": classes,
                            "confusion_matrix_gold_rows_predicted_columns": matrix,
                            "four_state_macro_f1_diagnostic_not_native": statistics.mean(c["f1"] for c in classes),
                            "absent_state_zero_division": 0})
    return diagnostics


def character_f1(gold, predicted, both_empty=1):
    if both_empty not in (0, 1):
        raise ValueError("Both-empty convention must be 0 or 1")
    gold, predicted = set(gold), set(predicted)
    if not gold and not predicted:
        return float(both_empty)
    return 2 * len(gold & predicted) / (len(gold) + len(predicted))


def validate_offsets(offsets, raw_length):
    if not isinstance(offsets, list) or any(type(i) is not int or not 0 <= i < raw_length for i in offsets):
        raise ValueError("Invalid full raw gold character indices")
    if len(offsets) != len(set(offsets)):
        raise ValueError("Duplicate full raw gold character indices")


def raw_projection(row, tokenizer, max_length):
    """Project frozen PhoBERT pieces through saved PyVi text; never fill raw gaps."""
    raw, text = row["text"], row["model_text"]
    validate_offsets(row["span_indices"], len(raw))
    gold = set(row["span_indices"])
    tokens = tokenizer.tokenize(text)
    plain_ids = tokenizer.convert_tokens_to_ids(tokens)
    if plain_ids != tokenizer.encode(text, add_special_tokens=False):
        raise ValueError("Frozen token-to-ID parity failed")
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if budget < 0:
        raise ValueError("Maximum length cannot fit special tokens")
    retained = plain_ids[:budget]
    special = tokenizer.get_special_tokens_mask(retained, already_has_special_tokens=False)
    active_positions = [i for i, flag in enumerate(special) if not flag]
    if len(active_positions) != len(retained):
        raise ValueError("Special-token mask does not match retained token count")
    offsets, cursor, issue = [], 0, None
    for token in tokens:
        piece = token[:-2] if token.endswith("@@") else token
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not piece or not text.startswith(piece, cursor):
            issue = "subword_reconstruction_mismatch"
            break
        offsets.append((cursor, cursor + len(piece)))
        cursor += len(piece)
    if issue is None and text[cursor:].strip():
        issue = "unconsumed_segmented_characters"
    mapping, mapping_issue = segmented_to_raw(raw, text)
    issue = issue or mapping_issue
    result = {"raw_length": len(raw), "gold_raw_indices": sorted(gold),
              "projection_issue": issue, "truncated": len(tokens) > len(retained),
              "full_subword_count": len(tokens), "retained_subword_count": len(retained),
              "active_token_positions": active_positions,
              "token_raw_indices": None, "retained_raw_indices": None,
              "gold_beyond_truncation": None, "gold_unprojectable": None,
              "raw_nonspace_count": sum(not c.isspace() for c in raw)}
    if issue:
        return result
    all_chars = [sorted({i for i in mapping[start:end] if i is not None and not raw[i].isspace()})
                 for start, end in offsets]
    full = {i for chars in all_chars for i in chars}
    covered = {i for chars in all_chars[:len(retained)] for i in chars}
    result.update(token_raw_indices=all_chars[:len(retained)], retained_raw_indices=sorted(covered),
                  gold_beyond_truncation=sorted(gold & (full - covered)),
                  gold_unprojectable=sorted(gold - full))
    return result


def project_prediction(projection, labels):
    if any(type(label) is not int or label not in (0, 1) for label in labels):
        raise ValueError("Span predictions must be binary integers")
    if any(i >= len(labels) for i in projection["active_token_positions"]):
        raise ValueError("Span prediction length does not cover active positions")
    if projection["projection_issue"]:
        return None
    return sorted({char for position, chars in zip(projection["active_token_positions"],
                                                   projection["token_raw_indices"])
                   if labels[position] == 1 for char in chars})


def span_metrics(records):
    if not records:
        raise ValueError("Span metrics require a nonempty row list")
    supported = []
    for row in records:
        if bool(row["projection_issue"]) != (row["predicted_raw_indices"] is None):
            raise ValueError("Projection failure must be explicit, not an empty prediction")
        if row["projection_issue"] is None:
            supported.append(row)
    failed = len(records) - len(supported)
    coverage = {"total_rows": len(records), "supported_rows": len(supported), "failed_rows": failed,
                "supported_fraction": len(supported) / len(records),
                "failure_reasons": dict(Counter(r["projection_issue"] for r in records if r["projection_issue"])),
                "truncated_rows": sum(r["truncated"] for r in records),
                "supported_truncated_rows": sum(r["truncated"] for r in supported),
                "gold_characters_all_rows": sum(len(r["gold_raw_indices"]) for r in records),
                "gold_characters_failed_rows": sum(len(r["gold_raw_indices"]) for r in records if r["projection_issue"]),
                "gold_beyond_truncation_supported": sum(len(r["gold_beyond_truncation"]) for r in supported),
                "gold_unprojectable_supported": sum(len(r["gold_unprojectable"]) for r in supported),
                "raw_nonspace_supported": sum(r["raw_nonspace_count"] for r in supported),
                "retained_raw_nonspace_supported": sum(len(r["retained_raw_indices"]) for r in supported)}
    totals = Counter(tp=0, fp=0, fn=0)
    for row in supported:
        totals.update(set_counts(row["gold_raw_indices"], row["predicted_raw_indices"]))
    conventions = {}
    for empty in (1, 0):
        scores = [character_f1(r["gold_raw_indices"], r["predicted_raw_indices"], empty) for r in supported]
        conventions[f"both_empty_{empty}"] = {
            "supported_rows_mean_example_f1": statistics.mean(scores) if scores else None,
            "all_rows_mean_f1": statistics.mean(scores) if not failed else None,
            "all_rows_failure_zero_lower_bound": sum(scores) / len(records),
            "all_rows_failure_one_upper_bound": (sum(scores) + failed) / len(records)}
    return {"official_equivalence_claim": False, "gold_scope": "full_raw_comment_including_truncation",
            "coverage": coverage, "conventions": conventions,
            "supported_both_empty_rows": sum(not r["gold_raw_indices"] and not r["predicted_raw_indices"] for r in supported),
            "micro_character_set_supported_diagnostic": {**totals, **counts_prf(totals)}}


def dev_view_path(name, declared_path=None):
    if name not in VIEWS:
        raise ValueError("Only targets_dev and spans_dev are allowed; no test/train path accepted")
    expected = DATA_DIR / f"{name}.jsonl"
    candidate = expected if declared_path is None else ROOT / declared_path
    if candidate.resolve() != expected.absolute() or not candidate.resolve().is_relative_to(DATA_DIR.resolve()):
        raise ValueError("Only the fixed native dev view path is allowed")
    return candidate.resolve()


def source_evidence():
    evidence = []
    for repository, revision, path, expected_hash, cells in AUTHOR_SOURCES:
        encoded = urllib.parse.quote(path, safe="/")
        url = f"https://raw.githubusercontent.com/{repository}/{revision}/{encoded}"
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest().upper() != expected_hash:
            raise ValueError(f"Pinned author source differs: {path}")
        notebook = json.loads(payload)
        evidence.append({"repository": repository, "revision": revision, "path": path,
                         "url": f"https://github.com/{repository}/blob/{revision}/{encoded}",
                         "sha256": expected_hash, "inspected_cells_zero_based": list(cells),
                         "cell_source_sha256": {str(i): hashlib.sha256(
                             "".join(notebook["cells"][i]["source"]).encode()).hexdigest().upper() for i in cells}})
    return {"sources": evidence, "notebooks_executed": False, "notebook_outputs_exported": False}


def read_dev_views(config, lock):
    from src.train import stable_subset

    if (config["data_dir"] != "data/processed/pilot_v1" or config["test_evaluation_allowed"]
            or config["aux_dev_limit"] or not config["local_files_only"]):
        raise ValueError("Frozen full dev-only configuration required")
    manifest_path = DATA_DIR / "manifest.json"
    if sha256(manifest_path) != lock["data_manifest_sha256"]:
        raise ValueError("Frozen data manifest changed")
    manifest = read_json(manifest_path)
    if (manifest["protocol_id"] != config["protocol_id"] or manifest["test_texts_exported"]
            or manifest["test_labels_used"] or manifest["cross_task_train_dev_group_overlap"]
            or manifest["train_test_group_overlap"]):
        raise ValueError("Dev split protection violated")
    views, fingerprints = {}, {}
    for name, count in VIEWS.items():
        entry = manifest["files"][name]
        path = dev_view_path(name, entry["path"])
        if sha256(path) != entry["sha256"]:
            raise ValueError("Frozen dev view changed")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        dataset = "vithsd" if name == "targets_dev" else "vihos"
        if len(rows) != count or entry["rows"] != count or len({r["row_id"] for r in rows}) != count:
            raise ValueError("Native dev count or row uniqueness mismatch")
        for row in rows:
            if not all(re.fullmatch(r"[0-9a-f]{64}", row[k]) for k in ("row_id", "group_id")):
                raise ValueError("Only opaque hash identifiers can be exported")
            if not row["source_refs"] or any(not re.fullmatch(dataset + r"/dev:[0-9]+", ref) for ref in row["source_refs"]):
                raise ValueError("Non-native-dev row provenance rejected")
            if name == "targets_dev":
                target_set(row["target_labels"])
            else:
                validate_offsets(row["span_indices"], len(row["text"]))
        views[name] = stable_subset(rows, 0, config["subset_seed"])
        fingerprints[name] = hashlib.sha256(json.dumps([r["row_id"] for r in views[name]]).encode()).hexdigest()
        if fingerprints[name] != lock["subset_fingerprints"][name]:
            raise ValueError("Frozen native dev order changed")
    return views, fingerprints


def load_verified_caches(views, fingerprints, config, readiness):
    import torch
    from pyvi import ViTokenizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], revision=config["model_revision"],
                                             local_files_only=True, use_fast=False)
    tensors, projections, evidence = {}, [], {}
    locked_hashes = {str((ROOT / p).resolve()): h for p, h in readiness["cache_sha256"].items()}
    for name, rows in views.items():
        identity = {"rows": fingerprints[name], "revision": config["model_revision"],
                    "max_length": config["max_length"], "alignment_sha256": sha256(ROOT / "src/alignment.py"),
                    "contents": hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}
        cache_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        path = ROOT / "data/cache/pilot_v1" / f"{name}_{cache_id}.pt"
        audit_path = path.with_suffix(".json")
        for file in (path, audit_path):
            if not file.is_file() or sha256(file) != locked_hashes.get(str(file.resolve())):
                raise ValueError("Missing or changed frozen dev cache; rebuilding is forbidden")
        audit = read_json(audit_path)
        if audit["cache_identity"] != identity or audit["rows"] != len(rows):
            raise ValueError("Frozen cache identity mismatch")
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if any(len(tensor) != len(rows) for tensor in cached.values()):
            raise ValueError("Cached tensor row count mismatch")
        frozen_issues = Counter()
        for index, row in enumerate(rows):
            if ViTokenizer.tokenize(row["text"]) != row["model_text"]:
                raise ValueError("Saved PyVi model input no longer reproduces")
            payload, aligned = encode_aligned(row, tokenizer, config["max_length"])
            if set(cached) != set(payload) or any(cached[k][index].tolist() != v for k, v in payload.items()):
                raise ValueError(f"Frozen encoder/cache mismatch: {name} row {index}")
            if aligned["issue"]:
                frozen_issues[aligned["issue"]] += 1
            if name == "spans_dev":
                projection = raw_projection(row, tokenizer, config["max_length"])
                projection["frozen_label_alignment_issue"] = aligned["issue"]
                projections.append(projection)
        tensors[name] = cached
        evidence[name] = {"rows": len(rows), "cache_path": str(path.relative_to(ROOT)),
                          "cache_sha256": sha256(path), "audit_sha256": sha256(audit_path),
                          "cache_identity": identity, "all_cached_fields_match_frozen_encoder": True,
                          "pyvi_model_text_parity": True, "frozen_label_issues": dict(frozen_issues)}
        print(f"Verified {name}: {len(rows)} rows; cached token inputs unchanged", flush=True)
    return tensors, projections, evidence


def validate_runs(arms, seeds):
    base_path = ROOT / "configs/full_dev_v1.json"
    master_path = ROOT / "configs/aux_ablation_v1.json"
    lock = read_json(ROOT / "experiments/aux_ablation_v1/suite_lock.json")
    readiness = read_json(ROOT / "audits/aux_ablation_readiness_20261010.json")
    if (lock != readiness["lock"] or lock["test_loaded"] or lock["smoke_only"]
            or sha256(base_path) != lock["base_config_sha256"]
            or sha256(master_path) != lock["config_sha256"]):
        raise ValueError("Frozen auxiliary protocol/readiness mismatch")
    base = read_json(base_path)
    environment = {p: importlib.metadata.version(p) for p in lock["environment"]}
    if environment != lock["environment"]:
        raise ValueError("Frozen package environment mismatch")
    for path, digest in lock["code_sha256"].items():
        if sha256(within(ROOT / "src", ROOT / path)) != digest:
            raise ValueError("Frozen source changed")
    specs = []
    for arm in arms:
        for seed in seeds:
            config_path = base_path if arm == "mts" else ROOT / f"experiments/aux_ablation_v1/resolved_configs/{arm}.json"
            config_hash = lock["base_config_sha256"] if arm == "mts" else lock["arm_config_sha256"][arm]
            if sha256(config_path) != config_hash:
                raise ValueError("Frozen run configuration changed")
            config = read_json(config_path)
            folder = (ROOT / "experiments/full_dev_v1" if arm == "mts" else ROOT / "experiments/aux_ablation_v1" / arm) / f"multitask_seed{seed}"
            metadata, result = (read_json(folder / f"{name}.json") for name in ("metadata", "result"))
            expected = {"config": config, "config_sha256": config_hash, "seed": seed,
                        "variant": "multitask", "test_loaded": False, "smoke_only": False,
                        **{k: lock[k] for k in ("code_sha256", "environment", "data_manifest_sha256", "subset_fingerprints")}}
            if any(metadata.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Frozen run metadata mismatch: {arm}/{seed}")
            if (result["seed"] != seed or result["variant"] != "multitask" or result["test_loaded"]
                    or result["smoke_only"] or result["updates_completed"] != metadata["updates_per_epoch"] * config["epochs"]
                    or config["selection_metric"] != "primary_dev_macro_f1"):
                raise ValueError("Not a completed dev-selected run")
            history = read_json(folder / "history.json")
            selected = max(history, key=lambda row: row["primary_dev"]["macro_f1"])
            if result["best_epoch"] != selected["epoch"] or result["primary_dev"] != selected["primary_dev"]:
                raise ValueError("Stored primary-dev checkpoint selection mismatch")
            files = {name: sha256(folder / name) for name in
                     ("metadata.json", "result.json", "history.json", "best_model.pt")}
            if arm == "mts" and any(files[k] != v for k, v in lock["reference_mts"][str(seed)]["files"].items() if k in files):
                raise ValueError("Historical MTS reference changed")
            specs.append({"arm": arm, "seed": seed, "config": config, "folder": folder,
                          "evidence": {"folder": str(folder.relative_to(ROOT)), "files_sha256": files,
                                       "best_epoch": result["best_epoch"], "selection_metric": config["selection_metric"]}})
            print(f"Verified stored checkpoint {arm}/seed{seed}", flush=True)
    return base, lock, readiness, specs


def write_rows(path, records):
    path = within(DESTINATION, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=True, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)
    return sha256(path)


def infer_run(spec, views, tensors, projections, device, input_evidence):
    import torch
    from src.model import JournalPAC
    from src.train import autocast

    config, folder = spec["config"], spec["folder"]
    checkpoint = folder / "best_model.pt"
    if sha256(checkpoint) != spec["evidence"]["files_sha256"]["best_model.pt"]:
        raise ValueError("Selected checkpoint changed after preflight")
    model = JournalPAC(config, "multitask")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.requires_grad_(False)
    model.eval().to(device)
    target_predictions, span_predictions = [], []
    with torch.inference_mode():
        for name, predictions, head in (("targets_dev", target_predictions, "targets"),
                                        ("spans_dev", span_predictions, "spans")):
            for start in range(0, len(views[name]), config["eval_batch_size"]):
                stop = start + config["eval_batch_size"]
                ids = tensors[name]["input_ids"][start:stop].to(device)
                mask = tensors[name]["attention_mask"][start:stop].to(device)
                with autocast(config, device):
                    outputs = model(ids, mask)
                if not torch.isfinite(outputs[head]).all():
                    raise ValueError("Nonfinite auxiliary logits")
                predictions.extend(outputs[head].argmax(-1).cpu().tolist())
    del model
    target_records, span_records = [], []
    for row, pred in zip(views["targets_dev"], target_predictions):
        target_records.append({"row_id": row["row_id"], "group_id": row["group_id"], "split": "dev",
                               "gold_states": row["target_labels"], "predicted_states": pred})
    for row, projection, labels in zip(views["spans_dev"], projections, span_predictions):
        predicted = project_prediction(projection, labels)
        span_records.append({"row_id": row["row_id"], "group_id": row["group_id"], "split": "dev", **projection,
                             "predicted_active_subword_labels": [labels[i] for i in projection["active_token_positions"]],
                             "predicted_raw_indices": predicted,
                             "character_f1_both_empty_1": None if predicted is None else character_f1(projection["gold_raw_indices"], predicted, 1),
                             "character_f1_both_empty_0": None if predicted is None else character_f1(projection["gold_raw_indices"], predicted, 0)})
    if len(target_records) != VIEWS["targets_dev"] or len(span_records) != VIEWS["spans_dev"]:
        raise ValueError("Inference did not export every native dev row")
    destination = DESTINATION / spec["arm"] / f"seed{spec['seed']}"
    prediction_hashes = {"targets_dev": write_rows(destination / "targets_dev_predictions.jsonl", target_records),
                         "spans_dev": write_rows(destination / "spans_dev_predictions.jsonl", span_records)}
    gold = [r["gold_states"] for r in target_records]
    report = {"version": VERSION, "arm": spec["arm"], "seed": spec["seed"], "device": str(device),
              "target_head_supervised": config["target_loss_weight"] > 0,
              "span_head_supervised": config["span_loss_weight"] > 0,
              "target_order": TARGETS, "target_states": STATES,
              "target_detection": target_metrics(gold, target_predictions),
              "target_with_level": target_metrics(gold, target_predictions, True),
              "per_target_diagnostics_not_native": per_target_diagnostics(gold, target_predictions),
              "span_characters": span_metrics(span_records), "checkpoint": spec["evidence"],
              "input_evidence": input_evidence, "prediction_sha256": prediction_hashes,
              "test_loaded": False, "raw_text_exported": False, "training_performed": False,
              "posthoc_dev_only": True, "official_end_to_end_equivalence_claim": False}
    write_json(destination / "metrics.json", report)
    return report


def aggregate_runs(reports):
    summary = []
    for arm in ARMS:
        runs = [r for r in reports if r["arm"] == arm]
        if not runs:
            continue
        metrics = {}
        for run in runs:
            values = {f"{task}.{key}": run[task][key] for task in ("target_detection", "target_with_level")
                      for key in ("mean_example_precision", "mean_example_recall", "harmonic_of_mean_pr_f1")}
            for convention, scores in run["span_characters"]["conventions"].items():
                values.update({f"span.{convention}.{key}": value for key, value in scores.items()})
            for diagnostic in run.get("per_target_diagnostics_not_native", []):
                for state in diagnostic["per_state"]:
                    values.update({f"diagnostic.{diagnostic['target']}.{state['name']}.{key}": state[key]
                                   for key in ("gold_support", "predicted_count", "precision", "recall", "f1")})
            for key, value in values.items():
                metrics.setdefault(key, {})[str(run["seed"])] = value
        summary.append({"arm": arm, "seeds": [r["seed"] for r in runs],
                        "metrics": {key: {"by_seed": values,
                                          "mean": statistics.mean(values.values()) if all(v is not None for v in values.values()) else None,
                                          "sample_sd": statistics.stdev(values.values()) if len(values) > 1 and all(v is not None for v in values.values()) else None}
                                    for key, values in metrics.items()}})
    return {"version": VERSION, "summary": summary, "runs": len(reports), "test_loaded": False,
            "complete_nine_runs": {(r["arm"], r["seed"]) for r in reports} == {(a, s) for a in ARMS for s in SEEDS},
            "scope": "Posthoc, same-source development auxiliary analysis; no significance or official-equivalence claim"}


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", type=str.lower, choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N; inference must be scheduled by the parent")
    parser.add_argument("--preflight", action="store_true", help="CPU-only provenance/cache/projection checks; no model loading or inference")
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", args.device):
        raise ValueError("Device must be cpu, cuda, or cuda:N")
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate arms/seeds are not allowed")
    import torch

    torch.set_num_threads(4)
    base, lock, readiness, specs = validate_runs(args.arms, args.seeds)
    sources = source_evidence()
    views, fingerprints = read_dev_views(base, lock)
    tensors, projections, cache_evidence = load_verified_caches(views, fingerprints, base, readiness)
    evidence = {"evaluator_sha256": sha256(Path(__file__)), "manifest_sha256": lock["data_manifest_sha256"],
                "code_sha256": lock["code_sha256"], "environment": lock["environment"],
                "caches": cache_evidence, "author_sources": sources}
    preflight = {"version": VERSION, "input_evidence": evidence,
                 "checkpoints": [{"arm": s["arm"], "seed": s["seed"], **s["evidence"]} for s in specs],
                 "rows": {k: len(v) for k, v in views.items()},
                 "projection_supported_rows": sum(p["projection_issue"] is None for p in projections),
                 "projection_failure_reasons": dict(Counter(p["projection_issue"] for p in projections if p["projection_issue"])),
                 "truncated_span_rows": sum(p["truncated"] for p in projections),
                 "test_loaded": False, "model_loaded": False, "inference_performed": False,
                 "old_caches_written": False, "created_at": datetime.now(timezone.utc).isoformat()}
    write_json(DESTINATION / "preflight.json", preflight)
    if args.preflight:
        print(json.dumps({k: preflight[k] for k in ("rows", "projection_supported_rows", "projection_failure_reasons", "inference_performed")}, indent=2))
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable")
        if torch.cuda.mem_get_info(device)[0] < base["min_free_gpu_gib"] * 1024**3:
            raise RuntimeError("Insufficient free GPU memory; queue inference after other jobs")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    reports = []
    for spec in specs:
        print(f"Inferring {spec['arm']}/seed{spec['seed']}, device={device}; DEV ONLY", flush=True)
        reports.append(infer_run(spec, views, tensors, projections, device, evidence))
        write_json(DESTINATION / "summary.json", aggregate_runs(reports))
    print(f"Completed {len(reports)} runs; artifacts: {DESTINATION}; test remains locked", flush=True)


if __name__ == "__main__":
    main()
