"""Reproducible Per-Seed Mask Overlap Audit Between Escalated and Abstained Sets (Protocols 19 & 20).

Verifies per-example boolean masks (escalated vs. abstained at target 20% DEV quantile) across
seeds 42, 2024, 3407 on ViCorpReviews TEST (2,122 rows) for:
- Protocol 19 (`soft_partialcal` + `disagreement_entropy`)
- Protocol 20 (`soft_allcal` + `entropy_only`)
- Protocol 20 (`soft_allcal` + `disagreement_entropy`)
- Protocol 20 (`soft_allcal_tau30` + `disagreement_entropy`)

Enforces strict write-once immutability, records all input/checkpoint SHA-256 hashes, and exports zero raw text.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

for k, v in {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}.items():
    os.environ[k] = v

import numpy as np
import torch
from pyvi import ViTokenizer
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.full_data_benchmark import build_model as build_vicorp_model, master_config as vicorp_master, resolved as vicorp_resolved
from tools.audit_common import read_json, sha256, write_csv, write_json
from tools.evaluate_calibration_controlled_cascade_v3_20261123 import apply_controlled_online_cascade
from tools.evaluate_cascade_online_e2e_v2_20261123 import (
    SEEDS,
    apply_online_threshold_cascade,
    encode_texts,
    fit_temperature_nll,
    infer_probs,
    shannon_entropy,
    temp_scale,
)

OUT_DIR = ROOT / "audits/escalation_abstention_mask_overlap_20261124"


def main():
    analysis_path = OUT_DIR / "mask_overlap_analysis.json"
    if analysis_path.exists():
        raise FileExistsError(
            f"Strict write-once guard: {analysis_path} already exists. "
            "Create a new versioned output directory instead of overwriting."
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dev_path = ROOT / "data/processed/vicorpreviews_native_v1/dev.jsonl"
    test_path = ROOT / "data/raw/vicorpreviews_received_20261011/hsd_dataset_test.csv"
    tracked_hashes = {
        "tools/verify_escalation_abstention_mask_overlap_20261124.py": sha256(Path(__file__)),
        "data/processed/vicorpreviews_native_v1/dev.jsonl": sha256(dev_path),
        "data/raw/vicorpreviews_received_20261011/hsd_dataset_test.csv": sha256(test_path),
    }

    device = torch.device("cuda")
    vihsd_cfg = read_json(ROOT / "configs/full_dev_v1.json")
    vicorp_c = vicorp_master()
    phobert_tok = AutoTokenizer.from_pretrained(vihsd_cfg["model_name"], revision=vihsd_cfg["model_revision"], local_files_only=True, use_fast=False)
    xlmr_tok = AutoTokenizer.from_pretrained(ROOT / vicorp_c["model_dir"], local_files_only=True, use_fast=True)

    dev_rows = sorted([json.loads(l) for l in dev_path.read_text(encoding="utf-8").splitlines() if l.strip()], key=lambda r: r["row_id"])
    dev_gold = np.asarray([r["main_label"] for r in dev_rows], dtype=np.int64)

    with open(test_path, encoding="utf-8-sig", newline="") as f:
        test_csv = list(csv.DictReader(f))
    test_raw = [r["review"] for r in test_csv]
    test_seg = [ViTokenizer.tokenize(t) for t in test_raw]
    ds_pho = encode_texts(test_seg, phobert_tok, 256)
    ds_xlmr = encode_texts(test_raw, xlmr_tok, 256)

    p1_dev, p2_dev, p1_test, p2_test = {}, {}, {}, {}
    for arm, d_dev, d_test, ds, bs in (
        ("phobert_linear", p1_dev, p1_test, ds_pho, 64),
        ("xlmr_large_linear", p2_dev, p2_test, ds_xlmr, 32),
    ):
        base = vicorp_resolved(vicorp_c, arm, smoke=False)
        for s in SEEDS:
            folder = ROOT / f"experiments/full_data_benchmark_v1/{arm}_seed{s}"
            res = read_json(folder / "result.json")
            ckpt = folder / f"selected_epoch{res['best_epoch']}.pt"
            dev_pred = folder / "dev_predictions.jsonl"
            tracked_hashes[str(ckpt.relative_to(ROOT))] = sha256(ckpt)
            tracked_hashes[str(dev_pred.relative_to(ROOT))] = sha256(dev_pred)

            recs = sorted([json.loads(l) for l in dev_pred.read_text(encoding="utf-8").splitlines() if l.strip()], key=lambda r: r["row_id"])
            d_dev[s] = np.asarray([r["probabilities"] for r in recs], dtype=np.float64)
            model = build_vicorp_model(base, arm, s).to(device)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            d_test[s], _ = infer_probs(model, ds, bs, device)
            del model
            torch.cuda.empty_cache()

    by_variant = {
        "protocol_19_soft_partialcal_tau20_disagreement": {},
        "protocol_20_soft_allcal_tau20_entropy": {},
        "protocol_20_soft_allcal_tau20_disagreement": {},
        "protocol_20_soft_allcal_tau30_disagreement": {},
    }
    csv_rows = []

    for s in SEEDS:
        t1 = fit_temperature_nll(p1_dev[s], dev_gold)
        t2 = fit_temperature_nll(p2_dev[s], dev_gold)
        ent1_d = shannon_entropy(p1_dev[s])
        ent1_t = shannon_entropy(p1_test[s])
        tau20 = float(np.quantile(ent1_d, 0.80))
        tau30 = float(np.quantile(ent1_d, 0.70))
        abstain_pho20 = ent1_t >= tau20

        c1_d, c2_d = temp_scale(p1_dev[s], t1), temp_scale(p2_dev[s], t2)
        c1_t, c2_t = temp_scale(p1_test[s], t1), temp_scale(p2_test[s], t2)

        for vname, thr_esc, mode, add_dis in (
            ("protocol_19_soft_partialcal_tau20_disagreement", tau20, "soft_partialcal", True),
            ("protocol_20_soft_allcal_tau20_entropy", tau20, "soft_allcal", False),
            ("protocol_20_soft_allcal_tau20_disagreement", tau20, "soft_allcal", True),
            ("protocol_20_soft_allcal_tau30_disagreement", tau30, "soft_allcal", True),
        ):
            esc_d = ent1_d >= thr_esc
            esc_t = ent1_t >= thr_esc
            probs_d, _ = apply_controlled_online_cascade(p1_dev[s], p2_dev[s], "entropy", thr_esc, mode, t1, t2)
            probs_t, _ = apply_controlled_online_cascade(p1_test[s], p2_test[s], "entropy", thr_esc, mode, t1, t2)

            dis_d = np.zeros(len(dev_gold))
            dis_d[esc_d] = 0.5 * np.abs(c1_d[esc_d] - c2_d[esc_d]).sum(axis=1)
            dis_t = np.zeros(len(test_raw))
            dis_t[esc_t] = 0.5 * np.abs(c1_t[esc_t] - c2_t[esc_t]).sum(axis=1)

            defer_d = shannon_entropy(probs_d) + (0.5 * dis_d if add_dis else 0.0)
            defer_t = shannon_entropy(probs_t) + (0.5 * dis_t if add_dis else 0.0)
            thr_abs20 = float(np.quantile(defer_d, 0.80))
            abstain_t = defer_t >= thr_abs20

            rec = {
                "variant": vname,
                "seed": s,
                "esc_threshold_dev": round(thr_esc, 6),
                "abstain20_threshold_dev": round(thr_abs20, 6),
                "test_escalated_count": int(esc_t.sum()),
                "test_abstained_count": int(abstain_t.sum()),
                "intersection_esc_and_abstain": int((esc_t & abstain_t).sum()),
                "escalated_but_kept_by_ai": int((esc_t & ~abstain_t).sum()),
                "non_escalated_but_abstained": int((~esc_t & abstain_t).sum()),
                "symmetric_diff_count": int((esc_t ^ abstain_t).sum()),
                "jaccard_overlap": round(float((esc_t & abstain_t).sum() / max(1, (esc_t | abstain_t).sum())), 6),
                "exact_mask_match_with_escalated": bool(np.array_equal(esc_t, abstain_t)),
                "exact_mask_match_with_phobert_abstain20": bool(np.array_equal(abstain_pho20, abstain_t)),
                "non_esc_defer_max_test": round(float(defer_t[~esc_t].max()), 6),
                "esc_defer_min_test": round(float(defer_t[esc_t].min()), 6),
                "strict_score_separation_on_test": bool(float(defer_t[~esc_t].max()) < thr_abs20 < float(defer_t[esc_t].min())),
            }
            by_variant[vname][str(s)] = rec
            csv_rows.append(rec)

    payload = {
        "audit_id": "escalation_abstention_mask_overlap_20261124",
        "date": "2026-11-24",
        "posthoc_after_protocol18_test_access": True,
        "raw_text_exported": False,
        "test_rows": len(test_raw),
        "by_variant_and_seed": by_variant,
        "input_sha256": tracked_hashes,
    }
    write_json(analysis_path, payload)
    write_csv(OUT_DIR / "mask_overlap_by_seed.csv", csv_rows, list(csv_rows[0]))
    print("Saved reproducible mask overlap audit to:", analysis_path)


if __name__ == "__main__":
    main()
