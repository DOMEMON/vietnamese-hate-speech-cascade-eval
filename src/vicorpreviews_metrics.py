"""Private native-dev phrase-offset diagnostics with explicit unknown gold."""
from __future__ import annotations

import json
import os
import statistics
from collections import Counter

from tools.evaluate_native_aux_dev import character_f1, project_prediction, raw_projection, span_metrics


def prepare_projection(row, tokenizer, max_length):
    if row["source_split"] != "dev":
        raise ValueError("Native span exporter is dev-only")
    known = bool(row["span_diagnostic"]["safe_unique_projection"])
    intervals = row["raw_span_intervals"] if known else None
    if known and intervals is None:
        raise ValueError("Known phrase gold lacks raw intervals")
    gold = sorted({i for start, end in intervals or [] for i in range(start, end)}) if known else None
    # The projection algorithm needs a set; unknown gold is restored explicitly before export.
    projection = raw_projection(dict(row, span_indices=gold or []), tokenizer, max_length)
    projection.update(gold_available=known, gold_raw_indices=gold,
                      gold_beyond_truncation=projection["gold_beyond_truncation"] if known else None,
                      gold_unprojectable=projection["gold_unprojectable"] if known else None)
    return projection


def native_span_summary(records):
    if not records:
        raise ValueError("Native span diagnostics require dev rows")
    for row in records:
        if row["gold_available"] != (row["gold_raw_indices"] is not None):
            raise ValueError("Unknown span gold must be explicit null")
        if bool(row["projection_issue"]) != (row["predicted_raw_indices"] is None):
            raise ValueError("Projection failure must be explicit null")
    known = [r for r in records if r["gold_available"]]
    supported = [r for r in known if r["predicted_raw_indices"] is not None]
    positive = [r for r in supported if r["gold_raw_indices"]]
    empty = [r for r in supported if not r["gold_raw_indices"]]
    return {
        "official_benchmark_equivalence_claim": False,
        "scope": "Private native-dev uniquely reconstructed raw phrase offsets; full gold includes truncation",
        "rows_all_official_dev": len(records), "gold_known_rows": len(known),
        "gold_unknown_rows": len(records) - len(known), "gold_known_projection_supported_rows": len(supported),
        "projection_failure_rows_all_dev": sum(bool(r["projection_issue"]) for r in records),
        "projection_failure_reasons": dict(Counter(r["projection_issue"] for r in records if r["projection_issue"])),
        "known_gold_diagnostics": span_metrics(known) if known else None,
        "positive_gold_supported_rows": len(positive), "empty_gold_supported_rows": len(empty),
        "positive_gold_mean_character_f1": statistics.mean(character_f1(r["gold_raw_indices"], r["predicted_raw_indices"]) for r in positive) if positive else None,
        "positive_gold_any_prediction_recall": sum(bool(r["predicted_raw_indices"]) for r in positive) / len(positive) if positive else None,
        "empty_gold_false_positive_rate": sum(bool(r["predicted_raw_indices"]) for r in empty) / len(empty) if empty else None,
        "all_rows_character_f1": None if len(known) != len(records) or len(supported) != len(records) else statistics.mean(character_f1(r["gold_raw_indices"], r["predicted_raw_indices"]) for r in records),
        "explanation_faithfulness_claim": False,
    }


def export_native_span_predictions(model, dataset, rows, config, device, path):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from .train import autocast
    from tools.audit_common import sha256

    if config["test_evaluation_allowed"] or any(r["source_split"] != "dev" for r in rows):
        raise ValueError("Native auxiliary export is development-only")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], revision=config["model_revision"],
                                             local_files_only=True, use_fast=False)
    model.eval()
    records, offset = [], 0
    with torch.inference_mode():
        for cpu in DataLoader(dataset, batch_size=config["eval_batch_size"]):
            with autocast(config, device):
                output = model(cpu["input_ids"].to(device), cpu["attention_mask"].to(device))
            if not torch.isfinite(output["spans"]).all():
                raise ValueError("Nonfinite native auxiliary logits")
            for labels in output["spans"].argmax(-1).cpu().tolist():
                row = rows[offset]
                projection = prepare_projection(row, tokenizer, config["max_length"])
                records.append({"row_id": row["row_id"], "group_id": row["group_id"], "split": "dev",
                                "native_main_gold": row["main_label"], **projection,
                                "predicted_active_subword_labels": [labels[i] for i in projection["active_token_positions"]],
                                "predicted_raw_indices": project_prediction(projection, labels)})
                offset += 1
    if offset != len(rows):
        raise ValueError("Native auxiliary export row count mismatch")
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")
    os.replace(temporary, path)
    return dict(native_span_summary(records), prediction_sha256=sha256(path),
                span_head_supervised=config["span_loss_weight"] > 0, test_loaded=False, raw_text_exported=False)
