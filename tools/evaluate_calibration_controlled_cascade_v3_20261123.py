"""Protocol 20 (V3): Calibration-Controlled Factorial Ablation (Temperature Scaling x Fusion Rule).

Strict write-once audit that leaves Protocol 18 and Protocol 19 completely untouched.
Isolates the effect of DEV temperature scaling (T1, T2) from soft collaborative fusion:
1. Temperature-scaled single-model controls (phobert_linear_cal, phobert_pac_cal, student_kd_cal, xlmr_large_cal).
2. Full 2x2 factorial under identical online DEV-threshold routing:
   {uncalibrated, all-calibrated (T1, T2)} x {hard replace, soft 50/50 fusion}.
3. 5,000-replicate paired connected-component cluster bootstrap 95% CIs on ALL FOUR metrics:
   Macro-F1, ECE-15, Brier Score, and NLL.
4. Standard AURC@[0,1], pAURC@[0.5,1], and online DEV-threshold abstention across calibrated single models,
   calibrated hard replace, calibrated soft cascade (tau20 and tau30 verifying k_esc > k_abs), and full ensemble.
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

for k, v in {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}.items():
    os.environ[k] = v

import numpy as np
import torch
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from pyvi import ViTokenizer
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.full_data_benchmark import build_model as build_vicorp_model, master_config as vicorp_master, resolved as vicorp_resolved
from tools.analyze_aux_ablation import SEEDS, sign_flip_diagnostic
from tools.analyze_vicorpreviews_native import group_design, draw_group_weights, score_matrices
from tools.audit_common import read_json, sha256, text_id, text_key, write_csv, write_json
from tools.evaluate_cascade_online_e2e_v2_20261123 import (
    VICORP_MAP,
    ece_15_bins,
    encode_texts,
    extended_metrics,
    fit_temperature_nll,
    infer_probs,
    shannon_entropy,
    temp_scale,
)

CONFIG_PATH = ROOT / "configs/calibration_controlled_cascade_v3.json"


def apply_controlled_online_cascade(
    p1: np.ndarray,
    p2: np.ndarray,
    routing: str,
    threshold: float,
    mode: str,
    t1: float,
    t2: float,
    random_seed: int | None = None,
) -> tuple[np.ndarray, float]:
    """Per-example online cascade separating Stage-1/2 temperature scaling from fusion rule."""
    if routing == "entropy":
        esc = shannon_entropy(p1) >= threshold
    elif routing == "1_minus_conf":
        esc = (1.0 - p1.max(axis=1)) >= threshold
    elif routing == "bernoulli":
        rng = np.random.default_rng(random_seed)
        esc = rng.random(len(p1)) < threshold
    else:
        raise ValueError(f"Unknown routing: {routing}")

    c1 = temp_scale(p1, t1)
    c2 = temp_scale(p2, t2)

    if mode == "replace_uncal":
        out = p1.copy()
        if esc.any():
            out[esc] = p2[esc]
    elif mode == "replace_allcal":
        out = c1.copy()
        if esc.any():
            out[esc] = c2[esc]
    elif mode == "soft_uncal":
        out = p1.copy()
        if esc.any():
            out[esc] = 0.5 * p1[esc] + 0.5 * p2[esc]
    elif mode == "soft_partialcal":
        # Protocol 19 mode: raw p1 on non-escalated, calibrated 50/50 on escalated
        out = p1.copy()
        if esc.any():
            out[esc] = 0.5 * c1[esc] + 0.5 * c2[esc]
    elif mode == "soft_allcal":
        # Fully calibrated: calibrated p1 on non-escalated, calibrated 50/50 on escalated
        out = c1.copy()
        if esc.any():
            out[esc] = 0.5 * c1[esc] + 0.5 * c2[esc]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return out, float(esc.mean())


def paired_cluster_bootstrap_4metrics(
    gold: np.ndarray,
    groups: list[str],
    cand_probs: dict[int, np.ndarray],
    ctrl_probs: dict[int, np.ndarray],
    replicates: int,
    seed: int,
) -> dict:
    """5,000-replicate paired cluster bootstrap for Macro-F1, ECE-15, Brier, and NLL."""
    inverse, members, strata = group_design(gold, groups)
    n_groups = len(members)
    cells = np.zeros((2, 3, n_groups, 9), dtype=np.int64)
    ece_stats = np.zeros((2, 3, n_groups, 15, 3), dtype=np.float64)
    # Per-group sums of [count, sum_brier, sum_nll]
    proper_stats = np.zeros((2, 3, n_groups, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)[gold]

    for ai, pdict in enumerate((ctrl_probs, cand_probs)):
        for si, s in enumerate(SEEDS):
            p = np.asarray(pdict[s], dtype=np.float64)
            pred = p.argmax(axis=1)
            conf = p.max(axis=1)
            corr = (pred == gold).astype(np.float64)
            bins = np.minimum((conf * 15).astype(int), 14)
            brier_i = np.square(p - eye3).sum(axis=1)
            nll_i = -np.log(np.clip(p[np.arange(len(gold)), gold], 1e-12, 1.0))

            np.add.at(cells[ai, si], (inverse, 3 * gold + pred), 1)
            np.add.at(ece_stats[ai, si, :, :, 0], (inverse, bins), 1.0)
            np.add.at(ece_stats[ai, si, :, :, 1], (inverse, bins), conf)
            np.add.at(ece_stats[ai, si, :, :, 2], (inverse, bins), corr)
            np.add.at(proper_stats[ai, si, :, 0], inverse, 1.0)
            np.add.at(proper_stats[ai, si, :, 1], inverse, brier_i)
            np.add.at(proper_stats[ai, si, :, 2], inverse, nll_i)

    rng = np.random.default_rng(seed)
    f1_d = np.empty((replicates, 3), dtype=np.float64)
    ece_d = np.empty((replicates, 3), dtype=np.float64)
    brier_d = np.empty((replicates, 3), dtype=np.float64)
    nll_d = np.empty((replicates, 3), dtype=np.float64)

    cells_mat = cells.transpose(2, 0, 1, 3).reshape(n_groups, -1).astype(np.float64)
    ece_mat = ece_stats.transpose(2, 0, 1, 3, 4).reshape(n_groups, -1)
    prop_mat = proper_stats.transpose(2, 0, 1, 3).reshape(n_groups, -1)

    for r in range(replicates):
        w = draw_group_weights(strata, n_groups, rng).astype(np.float64)
        cm = (w @ cells_mat).reshape(2, 3, 3, 3)
        f1_d[r] = score_matrices(cm)[1, :, 0] - score_matrices(cm)[0, :, 0]

        b_tot = (w @ ece_mat).reshape(2, 3, 15, 3)
        tot_n = b_tot[..., 0].sum(axis=-1).clip(min=1.0)
        ece_v = np.abs(b_tot[..., 2] - b_tot[..., 1]).sum(axis=-1) / tot_n
        ece_d[r] = ece_v[1] - ece_v[0]

        p_tot = (w @ prop_mat).reshape(2, 3, 3)
        denom = p_tot[..., 0].clip(min=1.0)
        brier_v = p_tot[..., 1] / denom
        nll_v = p_tot[..., 2] / denom
        brier_d[r] = brier_v[1] - brier_v[0]
        nll_d[r] = nll_v[1] - nll_v[0]

    cand_ms = [extended_metrics(gold, cand_probs[s]) for s in SEEDS]
    ctrl_ms = [extended_metrics(gold, ctrl_probs[s]) for s in SEEDS]
    df1 = [c["macro_f1"] - b["macro_f1"] for c, b in zip(cand_ms, ctrl_ms)]
    dece = [c["ece_15_bins"] - b["ece_15_bins"] for c, b in zip(cand_ms, ctrl_ms)]
    dbrier = [c["brier"] - b["brier"] for c, b in zip(cand_ms, ctrl_ms)]
    dnll = [c["nll"] - b["nll"] for c, b in zip(cand_ms, ctrl_ms)]

    return {
        "mean_delta_macro_f1": round(statistics.mean(df1), 6),
        "sd_delta_macro_f1": round(statistics.stdev(df1), 6),
        "f1_improved_seeds": sum(v > 0 for v in df1),
        "ci95_macro_f1": [round(float(x), 6) for x in np.quantile(f1_d.mean(axis=1), [0.025, 0.975])],
        "mean_delta_ece_15": round(statistics.mean(dece), 6),
        "sd_delta_ece_15": round(statistics.stdev(dece), 6),
        "ece_improved_seeds": sum(v < 0 for v in dece),
        "ci95_ece_15": [round(float(x), 6) for x in np.quantile(ece_d.mean(axis=1), [0.025, 0.975])],
        "mean_delta_brier": round(statistics.mean(dbrier), 6),
        "sd_delta_brier": round(statistics.stdev(dbrier), 6),
        "brier_improved_seeds": sum(v < 0 for v in dbrier),
        "ci95_brier": [round(float(x), 6) for x in np.quantile(brier_d.mean(axis=1), [0.025, 0.975])],
        "mean_delta_nll": round(statistics.mean(dnll), 6),
        "sd_delta_nll": round(statistics.stdev(dnll), 6),
        "nll_improved_seeds": sum(v < 0 for v in dnll),
        "ci95_nll": [round(float(x), 6) for x in np.quantile(nll_d.mean(axis=1), [0.025, 0.975])],
        "sign_flip_brier_descriptive": sign_flip_diagnostic(dbrier),
        "sign_flip_nll_descriptive": sign_flip_diagnostic(dnll),
    }


def compute_calibrated_abstention(
    gold_dev: np.ndarray,
    gold_test: np.ndarray,
    p1_dev: dict[int, np.ndarray],
    p2_dev: dict[int, np.ndarray],
    p1_test: dict[int, np.ndarray],
    p2_test: dict[int, np.ndarray],
    dev_thresholds: dict[int, dict],
    dev_t1: dict[int, float],
    dev_t2: dict[int, float],
) -> dict:
    """Compares standard AURC@[0,1], pAURC@[0.5,1], and online 10%/20% deferral across calibrated baselines & cascades."""
    n_test = len(gold_test)
    specs = (
        "phobert_linear_cal_entropy",
        "xlmr_large_cal_entropy",
        "online_entropy_replace_allcal_tau20_entropy",
        "online_entropy_soft_allcal_tau20_entropy_only",
        "online_entropy_soft_allcal_tau20_disagreement_entropy",
        "online_entropy_soft_allcal_tau30_disagreement_entropy",
        "full_ensemble_allcal_disagreement_entropy",
    )
    out = {}

    for sys_name in specs:
        aurc_full_list, paurc_50_list = [], []
        defer_10, defer_20 = [], []

        for s in SEEDS:
            c1_d, c2_d = temp_scale(p1_dev[s], dev_t1[s]), temp_scale(p2_dev[s], dev_t2[s])
            c1_t, c2_t = temp_scale(p1_test[s], dev_t1[s]), temp_scale(p2_test[s], dev_t2[s])
            tau20 = dev_thresholds[s]["entropy_tau20"]
            tau30 = dev_thresholds[s]["entropy_tau30"]

            if sys_name == "phobert_linear_cal_entropy":
                probs_d, defer_d = c1_d, shannon_entropy(c1_d)
                probs_t, defer_t = c1_t, shannon_entropy(c1_t)
            elif sys_name == "xlmr_large_cal_entropy":
                probs_d, defer_d = c2_d, shannon_entropy(c2_d)
                probs_t, defer_t = c2_t, shannon_entropy(c2_t)
            elif sys_name == "online_entropy_replace_allcal_tau20_entropy":
                probs_d, _ = apply_controlled_online_cascade(p1_dev[s], p2_dev[s], "entropy", tau20, "replace_allcal", dev_t1[s], dev_t2[s])
                probs_t, _ = apply_controlled_online_cascade(p1_test[s], p2_test[s], "entropy", tau20, "replace_allcal", dev_t1[s], dev_t2[s])
                defer_d, defer_t = shannon_entropy(probs_d), shannon_entropy(probs_t)
            elif sys_name == "online_entropy_soft_allcal_tau20_entropy_only":
                probs_d, _ = apply_controlled_online_cascade(p1_dev[s], p2_dev[s], "entropy", tau20, "soft_allcal", dev_t1[s], dev_t2[s])
                probs_t, _ = apply_controlled_online_cascade(p1_test[s], p2_test[s], "entropy", tau20, "soft_allcal", dev_t1[s], dev_t2[s])
                defer_d, defer_t = shannon_entropy(probs_d), shannon_entropy(probs_t)
            elif sys_name in ("online_entropy_soft_allcal_tau20_disagreement_entropy", "online_entropy_soft_allcal_tau30_disagreement_entropy"):
                thr = tau20 if "tau20" in sys_name else tau30
                probs_d, _ = apply_controlled_online_cascade(p1_dev[s], p2_dev[s], "entropy", thr, "soft_allcal", dev_t1[s], dev_t2[s])
                esc_d = shannon_entropy(p1_dev[s]) >= thr
                dis_d = np.zeros(len(gold_dev))
                dis_d[esc_d] = 0.5 * np.abs(c1_d[esc_d] - c2_d[esc_d]).sum(axis=1)
                defer_d = shannon_entropy(probs_d) + 0.5 * dis_d

                probs_t, _ = apply_controlled_online_cascade(p1_test[s], p2_test[s], "entropy", thr, "soft_allcal", dev_t1[s], dev_t2[s])
                esc_t = shannon_entropy(p1_test[s]) >= thr
                dis_t = np.zeros(n_test)
                dis_t[esc_t] = 0.5 * np.abs(c1_t[esc_t] - c2_t[esc_t]).sum(axis=1)
                defer_t = shannon_entropy(probs_t) + 0.5 * dis_t
            else:
                probs_d = 0.5 * c1_d + 0.5 * c2_d
                defer_d = shannon_entropy(probs_d) + 0.5 * (0.5 * np.abs(c1_d - c2_d).sum(axis=1))
                probs_t = 0.5 * c1_t + 0.5 * c2_t
                defer_t = shannon_entropy(probs_t) + 0.5 * (0.5 * np.abs(c1_t - c2_t).sum(axis=1))

            order = np.argsort(defer_t, kind="stable")
            wrong_sorted = (probs_t.argmax(axis=1)[order] != gold_test[order]).astype(np.float64)
            ks = np.arange(1, n_test + 1, dtype=np.float64)
            cum_risk = np.cumsum(wrong_sorted) / ks
            aurc_full_list.append(float(cum_risk.mean()))
            paurc_50_list.append(float(cum_risk[n_test // 2:].mean()))

            full_err = int(wrong_sorted.sum())
            for target_defer, store in ((0.10, defer_10), (0.20, defer_20)):
                thr = float(np.quantile(defer_d, 1.0 - target_defer))
                keep = defer_t < thr
                kept_m = extended_metrics(gold_test[keep], probs_t[keep])
                kept_err = int((probs_t[keep].argmax(axis=1) != gold_test[keep]).sum())
                store.append({
                    "realized_coverage": float(keep.mean()),
                    "realized_abstain_rate": float((~keep).mean()),
                    "retained_subset_macro_f1": kept_m["macro_f1"],
                    "retained_subset_off_f1": kept_m["off_f1"],
                    "retained_subset_hate_f1": kept_m["hate_f1"],
                    "retained_subset_error_rate": 1.0 - kept_m["accuracy"],
                    "retained_subset_clean_fpr": kept_m["clean_fpr"],
                    "errors_captured_pct": (full_err - kept_err) / max(1, full_err) * 100.0,
                })

        def agg(rows):
            return {k: round(statistics.mean(r[k] for r in rows), 6) for k in rows[0]}

        out[sys_name] = {
            "standard_aurc_0_100_mean": round(statistics.mean(aurc_full_list), 6),
            "standard_aurc_0_100_sd": round(statistics.stdev(aurc_full_list), 6),
            "partial_paurc_50_100_mean": round(statistics.mean(paurc_50_list), 6),
            "partial_paurc_50_100_sd": round(statistics.stdev(paurc_50_list), 6),
            "online_target_10pct_abstain": agg(defer_10),
            "online_target_20pct_abstain": agg(defer_20),
        }
    return out


def save_workbook(path: Path, tables: dict[str, list[dict]]):
    book = Workbook()
    book.remove(book.active)
    for name, rows in tables.items():
        if not rows:
            continue
        fields = list(dict.fromkeys(k for r in rows for k in r))
        sheet = book.create_sheet(name[:31])
        sheet.append(fields)
        for r in rows:
            sheet.append([json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else r.get(k) for k in fields])
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="193C55")
            sheet.column_dimensions[cell.column_letter].width = min(38, max(14, len(str(cell.value)) + 2))
    book.save(path)
    reopened = load_workbook(path, read_only=True)
    for name, rows in tables.items():
        if rows and reopened[name[:31]].max_row != len(rows) + 1:
            raise ValueError(f"Workbook verification failed for {name}")
    reopened.close()


def main():
    cfg = read_json(CONFIG_PATH)
    out_dir = ROOT / cfg["output_dir"]
    analysis_path = out_dir / "analysis.json"
    if analysis_path.exists():
        raise FileExistsError(
            f"Strict write-once guard: {analysis_path} already exists. "
            "Create a new versioned protocol/output directory instead of overwriting."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    tracked_hashes = {
        "configs/calibration_controlled_cascade_v3.json": sha256(CONFIG_PATH),
        cfg["protocol_path"]: sha256(ROOT / cfg["protocol_path"]),
        "tools/evaluate_calibration_controlled_cascade_v3_20261123.py": sha256(Path(__file__)),
    }
    for name, entry in cfg["datasets"].items():
        p = ROOT / entry["path"]
        d = sha256(p)
        if d != entry["sha256"]:
            raise ValueError(f"Hash mismatch for {name}")
        tracked_hashes[entry["path"]] = d

    device = torch.device("cuda")
    vihsd_cfg = read_json(ROOT / "configs/full_dev_v1.json")
    vicorp_c = vicorp_master()
    phobert_tok = AutoTokenizer.from_pretrained(vihsd_cfg["model_name"], revision=vihsd_cfg["model_revision"], local_files_only=True, use_fast=False)
    xlmr_tok = AutoTokenizer.from_pretrained(ROOT / vicorp_c["model_dir"], local_files_only=True, use_fast=True)

    dev_rows = [json.loads(l) for l in (ROOT / cfg["datasets"]["vicorp_dev_view"]["path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_rows.sort(key=lambda r: r["row_id"])
    vicorp_dev_gold = np.asarray([r["main_label"] for r in dev_rows], dtype=np.int64)

    with open(ROOT / cfg["datasets"]["vicorp_test_raw"]["path"], encoding="utf-8-sig", newline="") as f:
        test_csv = list(csv.DictReader(f))
    vicorp_test_raw = [r["review"] for r in test_csv]
    vicorp_test_seg = [ViTokenizer.tokenize(t) for t in vicorp_test_raw]
    vicorp_test_gold = np.asarray([VICORP_MAP[r["category"].strip()] for r in test_csv], dtype=np.int64)
    vicorp_test_groups = [text_id(text_key(t, "nfc_lower")) for t in vicorp_test_raw]

    print("Encoding ViCorpReviews TEST for Protocol 20 calibration-controlled factorial...", flush=True)
    ds_pho = encode_texts(vicorp_test_seg, phobert_tok, 256)
    ds_xlmr = encode_texts(vicorp_test_raw, xlmr_tok, 256)

    probs = defaultdict(lambda: defaultdict(dict))
    for arm in ("phobert_linear", "phobert_pac", "xlmr_large_linear", "student_kd"):
        is_xlmr = arm == "xlmr_large_linear"
        is_kd = arm == "student_kd"
        base_arm = "phobert_linear" if is_kd else arm
        base = vicorp_resolved(vicorp_c, base_arm, smoke=False)
        for s in SEEDS:
            folder = ROOT / (f"experiments/distillation_v1/student_kd_seed{s}" if is_kd else f"experiments/full_data_benchmark_v1/{arm}_seed{s}")
            res = read_json(folder / "result.json")
            ckpt = folder / f"selected_epoch{res['best_epoch']}.pt"
            tracked_hashes[str(ckpt.relative_to(ROOT))] = sha256(ckpt)
            dev_pred = folder / "dev_predictions.jsonl"
            tracked_hashes[str(dev_pred.relative_to(ROOT))] = sha256(dev_pred)
            recs = sorted([json.loads(l) for l in dev_pred.read_text(encoding="utf-8").splitlines() if l.strip()], key=lambda r: r["row_id"])
            probs[arm]["dev"][s] = np.asarray([r["probabilities"] for r in recs], dtype=np.float64)

            model = build_vicorp_model(base, base_arm, s).to(device)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            probs[arm]["test"][s], _ = infer_probs(model, ds_xlmr if is_xlmr else ds_pho, 32 if is_xlmr else 64, device)
            del model
            torch.cuda.empty_cache()
            print(f"Inferred {arm} seed {s}", flush=True)

    # Fit per-model NLL temperatures and scalar thresholds strictly on DEV
    dev_temps = defaultdict(dict)
    dev_thresholds = {}
    for s in SEEDS:
        for arm in ("phobert_linear", "phobert_pac", "student_kd", "xlmr_large_linear"):
            dev_temps[arm][s] = fit_temperature_nll(probs[arm]["dev"][s], vicorp_dev_gold)
        p1_d = probs["phobert_linear"]["dev"][s]
        ent_d = shannon_entropy(p1_d)
        mconf_d = 1.0 - p1_d.max(axis=1)
        dev_thresholds[s] = {
            "entropy_tau10": float(np.quantile(ent_d, 0.90)),
            "entropy_tau20": float(np.quantile(ent_d, 0.80)),
            "entropy_tau30": float(np.quantile(ent_d, 0.70)),
            "maxprob_gamma20": float(np.quantile(mconf_d, 0.80)),
            "T_phobert": round(dev_temps["phobert_linear"][s], 4),
            "T_pac": round(dev_temps["phobert_pac"][s], 4),
            "T_kd": round(dev_temps["student_kd"][s], 4),
            "T_xlmr": round(dev_temps["xlmr_large_linear"][s], 4),
        }

    # Build all apples-to-apples arms on TEST
    arms_test = defaultdict(dict)
    rates_test = defaultdict(list)
    for s in SEEDS:
        p1, p2 = probs["phobert_linear"]["test"][s], probs["xlmr_large_linear"]["test"][s]
        t1, t2 = dev_temps["phobert_linear"][s], dev_temps["xlmr_large_linear"][s]
        c1, c2 = temp_scale(p1, t1), temp_scale(p2, t2)

        for name, arr, rate in (
            ("phobert_linear_uncal", p1, 0.0),
            ("phobert_linear_cal", c1, 0.0),
            ("phobert_pac_uncal", probs["phobert_pac"]["test"][s], 0.0),
            ("phobert_pac_cal", temp_scale(probs["phobert_pac"]["test"][s], dev_temps["phobert_pac"][s]), 0.0),
            ("student_kd_uncal", probs["student_kd"]["test"][s], 0.0),
            ("student_kd_cal", temp_scale(probs["student_kd"]["test"][s], dev_temps["student_kd"][s]), 0.0),
            ("xlmr_large_uncal", p2, 1.0),
            ("xlmr_large_cal", c2, 1.0),
            ("full_ensemble_uncal", 0.5 * p1 + 0.5 * p2, 1.0),
            ("full_ensemble_allcal", 0.5 * c1 + 0.5 * c2, 1.0),
        ):
            arms_test[name][s] = arr
            rates_test[name].append(rate)

        for name, routing, thr, mode in (
            ("online_random20_allcal", "bernoulli", 0.20, "soft_allcal"),
            ("online_entropy_replace_uncal_tau20", "entropy", dev_thresholds[s]["entropy_tau20"], "replace_uncal"),
            ("online_entropy_replace_allcal_tau20", "entropy", dev_thresholds[s]["entropy_tau20"], "replace_allcal"),
            ("online_maxprob_replace_allcal_tau20", "1_minus_conf", dev_thresholds[s]["maxprob_gamma20"], "replace_allcal"),
            ("online_entropy_soft_uncal_tau20", "entropy", dev_thresholds[s]["entropy_tau20"], "soft_uncal"),
            ("online_entropy_soft_partialcal_tau20", "entropy", dev_thresholds[s]["entropy_tau20"], "soft_partialcal"),
            ("online_entropy_soft_allcal_tau10", "entropy", dev_thresholds[s]["entropy_tau10"], "soft_allcal"),
            ("online_entropy_soft_allcal_tau20", "entropy", dev_thresholds[s]["entropy_tau20"], "soft_allcal"),
            ("online_entropy_soft_allcal_tau30", "entropy", dev_thresholds[s]["entropy_tau30"], "soft_allcal"),
            ("online_maxprob_soft_allcal_tau20", "1_minus_conf", dev_thresholds[s]["maxprob_gamma20"], "soft_allcal"),
        ):
            arr, rate = apply_controlled_online_cascade(p1, p2, routing, thr, mode, t1, t2, random_seed=20000 + s)
            arms_test[name][s] = arr
            rates_test[name].append(rate)

    arm_order = [
        "phobert_linear_uncal", "phobert_linear_cal",
        "phobert_pac_uncal", "phobert_pac_cal",
        "student_kd_uncal", "student_kd_cal",
        "xlmr_large_uncal", "xlmr_large_cal",
        "online_random20_allcal",
        "online_entropy_replace_uncal_tau20", "online_entropy_replace_allcal_tau20", "online_maxprob_replace_allcal_tau20",
        "online_entropy_soft_uncal_tau20", "online_entropy_soft_partialcal_tau20",
        "online_entropy_soft_allcal_tau10", "online_entropy_soft_allcal_tau20", "online_entropy_soft_allcal_tau30",
        "online_maxprob_soft_allcal_tau20",
        "full_ensemble_uncal", "full_ensemble_allcal",
    ]
    summary_rows = []
    for name in arm_order:
        ms = [extended_metrics(vicorp_test_gold, arms_test[name][s]) for s in SEEDS]
        summary_rows.append({
            "system": name,
            "realized_stage2_rate_mean": round(statistics.mean(rates_test[name]), 4),
            "macro_f1_mean": round(statistics.mean(x["macro_f1"] for x in ms), 6),
            "macro_f1_sd": round(statistics.stdev(x["macro_f1"] for x in ms), 6),
            "off_f1_mean": round(statistics.mean(x["off_f1"] for x in ms), 6),
            "hate_f1_mean": round(statistics.mean(x["hate_f1"] for x in ms), 6),
            "clean_fpr_mean": round(statistics.mean(x["clean_fpr"] for x in ms), 6),
            "ece_15_mean": round(statistics.mean(x["ece_15_bins"] for x in ms), 6),
            "ece_15_sd": round(statistics.stdev(x["ece_15_bins"] for x in ms), 6),
            "brier_mean": round(statistics.mean(x["brier"] for x in ms), 6),
            "brier_sd": round(statistics.stdev(x["brier"] for x in ms), 6),
            "nll_mean": round(statistics.mean(x["nll"] for x in ms), 6),
            "nll_sd": round(statistics.stdev(x["nll"] for x in ms), 6),
        })

    # Key apples-to-apples contrasts on ALL 4 metrics (Macro-F1, ECE-15, Brier, NLL)
    contrasts = {}
    for cand, ctrl in (
        ("online_entropy_soft_allcal_tau20", "phobert_linear_cal"),
        ("online_entropy_soft_allcal_tau20", "phobert_pac_cal"),
        ("online_entropy_soft_allcal_tau20", "student_kd_cal"),
        ("online_entropy_soft_allcal_tau20", "online_random20_allcal"),
        ("online_entropy_soft_allcal_tau20", "online_entropy_replace_allcal_tau20"),
        ("online_entropy_soft_allcal_tau20", "online_maxprob_replace_allcal_tau20"),
        ("online_entropy_soft_allcal_tau20", "online_entropy_soft_partialcal_tau20"),
        ("online_entropy_soft_allcal_tau20", "xlmr_large_cal"),
        ("online_entropy_soft_allcal_tau20", "full_ensemble_allcal"),
        ("online_entropy_replace_allcal_tau20", "online_entropy_replace_uncal_tau20"),
        ("online_entropy_replace_allcal_tau20", "phobert_linear_cal"),
        ("online_entropy_soft_allcal_tau10", "phobert_linear_cal"),
        ("online_entropy_soft_allcal_tau30", "phobert_linear_cal"),
    ):
        contrasts[f"{cand}__vs__{ctrl}"] = paired_cluster_bootstrap_4metrics(
            vicorp_test_gold, vicorp_test_groups,
            arms_test[cand], arms_test[ctrl],
            cfg["bootstrap_replicates"], cfg["bootstrap_seed"],
        )

    abstention_cal = compute_calibrated_abstention(
        vicorp_dev_gold, vicorp_test_gold,
        probs["phobert_linear"]["dev"], probs["xlmr_large_linear"]["dev"],
        probs["phobert_linear"]["test"], probs["xlmr_large_linear"]["test"],
        dev_thresholds, dev_temps["phobert_linear"], dev_temps["xlmr_large_linear"],
    )

    for rel, expected in tracked_hashes.items():
        if sha256(ROOT / rel) != expected:
            raise ValueError(f"Tracked input changed: {rel}")

    payload = {
        "protocol_id": cfg["protocol_id"],
        "date": "2026-11-23",
        "posthoc_after_protocol18_test_access": True,
        "new_training_performed": False,
        "raw_text_exported": False,
        "dev_thresholds_and_temperatures": {str(s): dev_thresholds[s] for s in SEEDS},
        "calibration_controlled_vicorp_test_arms": summary_rows,
        "calibration_controlled_contrasts_4metrics": contrasts,
        "calibrated_selective_abstention": abstention_cal,
        "input_sha256": tracked_hashes,
        "disclosures": [
            "ViCorpReviews TEST was previously evaluated in Protocol 18; Protocol 20 is a post-hoc controlled mechanism ablation, not a fresh holdout",
            "All scalar temperatures and routing thresholds are fitted strictly on ViCorpReviews DEV",
            "Retained-subset abstention metrics measure AI performance on kept examples only; human reviewer accuracy/cost is unmodeled",
        ],
    }

    write_json(analysis_path, payload)
    contrast_rows = [{"contrast": k, **v} for k, v in contrasts.items()]
    abst_rows = [
        {
            "system": k,
            "aurc_0_100": v["standard_aurc_0_100_mean"],
            "aurc_0_100_sd": v["standard_aurc_0_100_sd"],
            "paurc_50_100": v["partial_paurc_50_100_mean"],
            "abstain10_cov": v["online_target_10pct_abstain"]["realized_coverage"],
            "abstain10_mf1": v["online_target_10pct_abstain"]["retained_subset_macro_f1"],
            "abstain10_err_cap": v["online_target_10pct_abstain"]["errors_captured_pct"],
            "abstain20_cov": v["online_target_20pct_abstain"]["realized_coverage"],
            "abstain20_mf1": v["online_target_20pct_abstain"]["retained_subset_macro_f1"],
            "abstain20_err_cap": v["online_target_20pct_abstain"]["errors_captured_pct"],
        }
        for k, v in abstention_cal.items()
    ]
    tables = {
        "cal_controlled_arms": summary_rows,
        "cal_controlled_contrasts": contrast_rows,
        "cal_abstention_summary": abst_rows,
    }
    for tname, trows in tables.items():
        write_csv(out_dir / f"{tname}.csv", trows, list(trows[0]))
    save_workbook(out_dir / "Calibration_Controlled_Cascade_V3_20261123.xlsx", tables)

    print("\n=== PROTOCOL 20: CALIBRATION-CONTROLLED FACTORIAL ON VICORP TEST (2,122 rows) ===")
    for r in summary_rows:
        print(
            f"  {r['system']:38s} | Esc={r['realized_stage2_rate_mean']*100:5.1f}% | "
            f"MF1={r['macro_f1_mean']:.6f}+/-{r['macro_f1_sd']:.4f} | "
            f"ECE={r['ece_15_mean']:.4f} | Brier={r['brier_mean']:.4f} | NLL={r['nll_mean']:.4f}"
        )
    print("\n=== PROTOCOL 20: KEY APPLES-TO-APPLES CONTRASTS (Macro-F1, ECE-15, Brier, NLL 95% CIs) ===")
    for k, v in contrasts.items():
        print(
            f"  {k:74s}\n"
            f"      dMF1  ={v['mean_delta_macro_f1']:+.6f} {v['ci95_macro_f1']} ({v['f1_improved_seeds']}/3) | "
            f"dECE  ={v['mean_delta_ece_15']:+.6f} {v['ci95_ece_15']} ({v['ece_improved_seeds']}/3)\n"
            f"      dBrier={v['mean_delta_brier']:+.6f} {v['ci95_brier']} ({v['brier_improved_seeds']}/3) | "
            f"dNLL  ={v['mean_delta_nll']:+.6f} {v['ci95_nll']} ({v['nll_improved_seeds']}/3)"
        )
    print("\n=== PROTOCOL 20: CALIBRATED SELECTIVE ABSTENTION (AURC@[0,1] & k_esc > k_abs) ===")
    for r in abst_rows:
        print(
            f"  {r['system']:54s} | AURC={r['aurc_0_100']:.6f} | pAURC={r['paurc_50_100']:.6f} | "
            f"@10%: cov={r['abstain10_cov']*100:4.1f}% MF1={r['abstain10_mf1']:.4f} cap={r['abstain10_err_cap']:4.1f}% | "
            f"@20%: cov={r['abstain20_cov']*100:4.1f}% MF1={r['abstain20_mf1']:.4f} cap={r['abstain20_err_cap']:4.1f}%"
        )


if __name__ == "__main__":
    main()
