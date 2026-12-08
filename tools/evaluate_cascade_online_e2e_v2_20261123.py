"""Protocol 19 (V2): Online Fixed-Threshold Cascade, True End-to-End Latency & Matched Aux Functional Controls.

Strict non-overwrite audit that leaves Protocol 18 untouched. Evaluates:
1. True per-example ONLINE threshold cascade (scalar thresholds tau_10%, tau_20%, gamma_10%, gamma_20%
   and temperatures T1, T2 determined strictly on ViCorpReviews DEV, applied independently per sample).
2. Balanced 3-way trade-off (Macro-F1, ECE-15, Brier, NLL, and compute) with 5,000-replicate paired
   cluster bootstrap 95% CIs on BOTH Macro-F1 and ECE-15.
3. True end-to-end wall-clock pipeline latency on RTX 5060 Ti (raw text -> PyVi -> PhoBERT tok ->
   Stage 1 GPU -> entropy routing -> conditional XLM-R tok -> conditional Stage 2 GPU -> fusion)
   in BOTH streaming online mode (batch_size=1, 500 rows, mean/p50/p95/p99) and batched production mode (2,122 rows).
4. Full-range AURC@[0.0, 1.0] AND partial pAURC@[0.5, 1.0], plus fixed DEV-threshold online abstention.
5. Matched factorial auxiliary control on SEAHateCheck-vi, ViCTSD TEST, and ViCorp TEST across all 18
   frozen ViHSD checkpoints: M0, MT, MS, MTS, TPerm, SRand (identical multitask graph & ViHSD pool).
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
import time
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
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.full_data_benchmark import build_model as build_vicorp_model, master_config as vicorp_master, resolved as vicorp_resolved
from src.model import JournalPAC
from tools.analyze_aux_ablation import LABELS, SEEDS, metrics as basic_metrics, sign_flip_diagnostic
from tools.analyze_vicorpreviews_native import group_design, draw_group_weights, score_matrices
from tools.audit_common import read_json, sha256, text_id, text_key, write_csv, write_json

CONFIG_PATH = ROOT / "configs/cascade_online_e2e_v2.json"
VICORP_MAP = {"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2}
AUX_ARMS = {
    "m0": "experiments/aux_ablation_v1/m0/multitask_seed{s}/best_model.pt",
    "mt": "experiments/aux_ablation_v1/mt/multitask_seed{s}/best_model.pt",
    "ms": "experiments/aux_ablation_v1/ms/multitask_seed{s}/best_model.pt",
    "mts": "experiments/full_dev_v1/multitask_seed{s}/best_model.pt",
    "tperm": "experiments/content_controls_v1/tperm/multitask_seed{s}/best_model.pt",
    "srand": "experiments/content_controls_v1/srand/multitask_seed{s}/best_model.pt",
}


def shannon_entropy(probs: np.ndarray) -> np.ndarray:
    return -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)


def temp_scale(probs: np.ndarray, temperature: float) -> np.ndarray:
    log_p = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
    log_p -= log_p.max(axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / exp_p.sum(axis=1, keepdims=True)


def fit_temperature_nll(probs: np.ndarray, gold: np.ndarray) -> float:
    def nll(t):
        s = temp_scale(probs, t)
        return float(-np.log(np.clip(s[np.arange(len(gold)), gold], 1e-12, 1.0)).mean())
    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def ece_15_bins(gold: np.ndarray, probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    conf = p.max(axis=1)
    corr = (p.argmax(axis=1) == gold)
    bins = np.minimum((conf * 15).astype(int), 14)
    return float(sum((bins == b).mean() * abs(corr[bins == b].mean() - conf[bins == b].mean()) for b in range(15) if (bins == b).any()))


def extended_metrics(gold: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    base = basic_metrics(gold, pred)
    cm = np.asarray(base["confusion_matrix"])
    support = cm.sum(1)
    ece = ece_15_bins(gold, probs)
    brier = float(np.square(probs - np.eye(3)[gold]).sum(axis=1).mean())
    nll = float(-np.log(np.clip(probs[np.arange(len(gold)), gold], 1e-12, 1.0)).mean())
    return {
        "macro_f1": float(base["macro_f1"]),
        "accuracy": float(base["accuracy"]),
        "clean_f1": float(base["f1"][0]),
        "off_f1": float(base["f1"][1]),
        "hate_f1": float(base["f1"][2]),
        "off_recall": float(base["recall"][1]),
        "hate_recall": float(base["recall"][2]),
        "clean_fpr": float(cm[0, 1:].sum() / max(1, support[0])),
        "harmful_to_clean_rate": float(cm[1:, 0].sum() / max(1, support[1:].sum())),
        "ece_15_bins": ece,
        "brier": brier,
        "nll": nll,
    }


def apply_online_threshold_cascade(
    p1: np.ndarray,
    p2: np.ndarray,
    routing: str,
    threshold: float,
    fusion: str,
    t1: float = 1.0,
    t2: float = 2.0,
    random_seed: int | None = None,
) -> tuple[np.ndarray, float]:
    """True per-example online routing using a fixed scalar threshold (no test ranking)."""
    if routing == "entropy":
        score = shannon_entropy(p1)
        esc = score >= threshold
    elif routing == "1_minus_conf":
        score = 1.0 - p1.max(axis=1)
        esc = score >= threshold
    elif routing == "bernoulli":
        rng = np.random.default_rng(random_seed)
        esc = rng.random(len(p1)) < threshold
    else:
        raise ValueError(f"Unknown online routing: {routing}")

    realized_rate = float(esc.mean())
    out = p1.copy()
    if esc.any():
        if fusion == "replace":
            out[esc] = p2[esc]
        elif fusion == "avg_uncal":
            out[esc] = 0.5 * p1[esc] + 0.5 * p2[esc]
        elif fusion == "avg_softT2":
            out[esc] = 0.5 * p1[esc] + 0.5 * temp_scale(p2[esc], t2)
        elif fusion == "avg_devfitT":
            out[esc] = 0.5 * temp_scale(p1[esc], t1) + 0.5 * temp_scale(p2[esc], t2)
        else:
            raise ValueError(f"Unknown fusion: {fusion}")
    return out, realized_rate


def paired_cluster_bootstrap_f1_and_ece(
    gold: np.ndarray,
    groups: list[str],
    cand_probs: dict[int, np.ndarray],
    ctrl_probs: dict[int, np.ndarray],
    replicates: int,
    seed: int,
) -> dict:
    """Paired connected-component cluster bootstrap for BOTH Macro-F1 and ECE-15 deltas."""
    inverse, members, strata = group_design(gold, groups)
    n_groups = len(members)
    # Precompute 3x3 confusion cells per group for fast vectorized Macro-F1 bootstrap
    cells = np.zeros((2, 3, n_groups, 9), dtype=np.int64)
    # Precompute 15-bin ECE stats per group: [count, sum_conf, sum_corr]
    ece_stats = np.zeros((2, 3, n_groups, 15, 3), dtype=np.float64)

    for ai, pdict in enumerate((ctrl_probs, cand_probs)):
        for si, s in enumerate(SEEDS):
            p = pdict[s]
            pred = p.argmax(axis=1)
            conf = p.max(axis=1)
            corr = (pred == gold).astype(np.float64)
            bins = np.minimum((conf * 15).astype(int), 14)
            np.add.at(cells[ai, si], (inverse, 3 * gold + pred), 1)
            np.add.at(ece_stats[ai, si, :, :, 0], (inverse, bins), 1.0)
            np.add.at(ece_stats[ai, si, :, :, 1], (inverse, bins), conf)
            np.add.at(ece_stats[ai, si, :, :, 2], (inverse, bins), corr)

    rng = np.random.default_rng(seed)
    f1_deltas = np.empty((replicates, 3), dtype=np.float64)
    ece_deltas = np.empty((replicates, 3), dtype=np.float64)
    cells_mat = cells.transpose(2, 0, 1, 3).reshape(n_groups, -1).astype(np.float64)
    ece_mat = ece_stats.transpose(2, 0, 1, 3, 4).reshape(n_groups, -1)

    for r in range(replicates):
        w = draw_group_weights(strata, n_groups, rng).astype(np.float64)
        cm = (w @ cells_mat).reshape(2, 3, 3, 3)
        scores = score_matrices(cm)
        f1_deltas[r] = scores[1, :, 0] - scores[0, :, 0]

        # Vectorized ECE from group bin totals
        b_tot = (w @ ece_mat).reshape(2, 3, 15, 3)
        counts = b_tot[..., 0]
        total_n = counts.sum(axis=-1, keepdims=True).clip(min=1.0)
        # |sum_corr - sum_conf| / total_n summed across bins == exact ECE!
        ece_vals = np.abs(b_tot[..., 2] - b_tot[..., 1]).sum(axis=-1) / total_n.squeeze(-1)
        ece_deltas[r] = ece_vals[1] - ece_vals[0]

    cand_ms = [extended_metrics(gold, cand_probs[s]) for s in SEEDS]
    ctrl_ms = [extended_metrics(gold, ctrl_probs[s]) for s in SEEDS]
    d_f1 = [c["macro_f1"] - b["macro_f1"] for c, b in zip(cand_ms, ctrl_ms)]
    d_ece = [c["ece_15_bins"] - b["ece_15_bins"] for c, b in zip(cand_ms, ctrl_ms)]
    d_off_rec = [c["off_recall"] - b["off_recall"] for c, b in zip(cand_ms, ctrl_ms)]
    d_hate_rec = [c["hate_recall"] - b["hate_recall"] for c, b in zip(cand_ms, ctrl_ms)]
    d_clean_fpr = [c["clean_fpr"] - b["clean_fpr"] for c, b in zip(cand_ms, ctrl_ms)]

    return {
        "mean_delta_macro_f1": round(statistics.mean(d_f1), 6),
        "sd_delta_macro_f1": round(statistics.stdev(d_f1), 6),
        "by_seed_delta_macro_f1": {str(s): round(v, 6) for s, v in zip(SEEDS, d_f1)},
        "positive_seeds_macro_f1": sum(v > 0 for v in d_f1),
        "ci95_macro_f1": [round(float(x), 6) for x in np.quantile(f1_deltas.mean(axis=1), [0.025, 0.975])],
        "mean_delta_ece_15": round(statistics.mean(d_ece), 6),
        "sd_delta_ece_15": round(statistics.stdev(d_ece), 6),
        "by_seed_delta_ece_15": {str(s): round(v, 6) for s, v in zip(SEEDS, d_ece)},
        "ece_improved_seeds": sum(v < 0 for v in d_ece),
        "ci95_ece_15": [round(float(x), 6) for x in np.quantile(ece_deltas.mean(axis=1), [0.025, 0.975])],
        "mean_delta_off_recall": round(statistics.mean(d_off_rec), 6),
        "mean_delta_hate_recall": round(statistics.mean(d_hate_rec), 6),
        "mean_delta_clean_fpr": round(statistics.mean(d_clean_fpr), 6),
        "sign_flip_macro_f1_descriptive": sign_flip_diagnostic(d_f1),
        "sign_flip_ece_descriptive": sign_flip_diagnostic(d_ece),
    }


def compute_full_and_partial_aurc(
    gold_dev: np.ndarray,
    gold_test: np.ndarray,
    p1_dev: dict[int, np.ndarray],
    p2_dev: dict[int, np.ndarray],
    p1_test: dict[int, np.ndarray],
    p2_test: dict[int, np.ndarray],
    tau20_by_seed: dict[int, float],
    dev_t1: dict[int, float],
    dev_t2: dict[int, float],
) -> dict:
    """Computes standard full AURC@[0,1], pAURC@[0.5,1], and online DEV-threshold abstention on TEST."""
    n_test = len(gold_test)
    out = {}

    for sys_name in ("phobert_linear_entropy", "xlmr_large_entropy", "online_devfitT_tau20_disagreement_entropy", "full_ensemble_devfitT_disagreement_entropy"):
        aurc_full_list, paurc_50_list = [], []
        online_defer_10, online_defer_20 = [], []

        for s in SEEDS:
            if sys_name == "phobert_linear_entropy":
                probs_dev, defer_dev = p1_dev[s], shannon_entropy(p1_dev[s])
                probs_test, defer_test = p1_test[s], shannon_entropy(p1_test[s])
            elif sys_name == "xlmr_large_entropy":
                probs_dev, defer_dev = p2_dev[s], shannon_entropy(p2_dev[s])
                probs_test, defer_test = p2_test[s], shannon_entropy(p2_test[s])
            elif sys_name == "online_devfitT_tau20_disagreement_entropy":
                probs_dev, _ = apply_online_threshold_cascade(p1_dev[s], p2_dev[s], "entropy", tau20_by_seed[s], "avg_devfitT", dev_t1[s], dev_t2[s])
                esc_dev = shannon_entropy(p1_dev[s]) >= tau20_by_seed[s]
                dis_dev = np.zeros(len(gold_dev))
                dis_dev[esc_dev] = 0.5 * np.abs(temp_scale(p1_dev[s][esc_dev], dev_t1[s]) - temp_scale(p2_dev[s][esc_dev], dev_t2[s])).sum(axis=1)
                defer_dev = shannon_entropy(probs_dev) + 0.5 * dis_dev

                probs_test, _ = apply_online_threshold_cascade(p1_test[s], p2_test[s], "entropy", tau20_by_seed[s], "avg_devfitT", dev_t1[s], dev_t2[s])
                esc_test = shannon_entropy(p1_test[s]) >= tau20_by_seed[s]
                dis_test = np.zeros(n_test)
                dis_test[esc_test] = 0.5 * np.abs(temp_scale(p1_test[s][esc_test], dev_t1[s]) - temp_scale(p2_test[s][esc_test], dev_t2[s])).sum(axis=1)
                defer_test = shannon_entropy(probs_test) + 0.5 * dis_test
            else:
                c1_d, c2_d = temp_scale(p1_dev[s], dev_t1[s]), temp_scale(p2_dev[s], dev_t2[s])
                probs_dev = 0.5 * c1_d + 0.5 * c2_d
                defer_dev = shannon_entropy(probs_dev) + 0.5 * (0.5 * np.abs(c1_d - c2_d).sum(axis=1))

                c1_t, c2_t = temp_scale(p1_test[s], dev_t1[s]), temp_scale(p2_test[s], dev_t2[s])
                probs_test = 0.5 * c1_t + 0.5 * c2_t
                defer_test = shannon_entropy(probs_test) + 0.5 * (0.5 * np.abs(c1_t - c2_t).sum(axis=1))

            # Exact standard Geifman & El-Yaniv AURC@[0, 1] via cumulative errors sorted by defer_test
            order = np.argsort(defer_test, kind="stable")
            wrong_sorted = (probs_test.argmax(axis=1)[order] != gold_test[order]).astype(np.float64)
            ks = np.arange(1, n_test + 1, dtype=np.float64)
            cum_risk = np.cumsum(wrong_sorted) / ks
            aurc_full = float(cum_risk.mean())  # exact Riemann integral over coverage in (0, 1]
            half_start = n_test // 2
            paurc_50 = float(cum_risk[half_start:].mean())
            aurc_full_list.append(aurc_full)
            paurc_50_list.append(paurc_50)

            # True ONLINE deferral using fixed DEV 90th / 80th percentile thresholds
            full_err = int(wrong_sorted.sum())
            for target_defer, store in ((0.10, online_defer_10), (0.20, online_defer_20)):
                thr = float(np.quantile(defer_dev, 1.0 - target_defer))
                keep = defer_test < thr
                kept_m = extended_metrics(gold_test[keep], probs_test[keep])
                kept_err = int((probs_test[keep].argmax(axis=1) != gold_test[keep]).sum())
                store.append({
                    "dev_threshold": thr,
                    "realized_coverage": float(keep.mean()),
                    "realized_abstain_rate": float((~keep).mean()),
                    "retained_subset_macro_f1": kept_m["macro_f1"],
                    "retained_subset_off_f1": kept_m["off_f1"],
                    "retained_subset_hate_f1": kept_m["hate_f1"],
                    "retained_subset_error_rate": 1.0 - kept_m["accuracy"],
                    "retained_subset_clean_fpr": kept_m["clean_fpr"],
                    "errors_captured_pct": (full_err - kept_err) / max(1, full_err) * 100.0,
                })

        def agg_list(rows):
            return {k: round(statistics.mean(r[k] for r in rows), 6) for k in rows[0]}

        out[sys_name] = {
            "standard_aurc_0_100_mean": round(statistics.mean(aurc_full_list), 6),
            "standard_aurc_0_100_sd": round(statistics.stdev(aurc_full_list), 6),
            "partial_paurc_50_100_mean": round(statistics.mean(paurc_50_list), 6),
            "partial_paurc_50_100_sd": round(statistics.stdev(paurc_50_list), 6),
            "online_dev_threshold_target_10pct_abstain": agg_list(online_defer_10),
            "online_dev_threshold_target_20pct_abstain": agg_list(online_defer_20),
            "scope_note": "Retained-subset metrics measure AI accuracy ONLY on kept examples; human reviewer accuracy/cost on abstained items is not modeled.",
        }
    return out


@torch.inference_mode()
def benchmark_true_e2e_latency(
    raw_texts: list[str],
    phobert_model,
    pac_model,
    xlmr_model,
    phobert_tok,
    xlmr_tok,
    tau10: float,
    tau20: float,
    t1: float,
    t2: float,
    device: torch.device,
    stream_rows: int = 500,
    warmup_rows: int = 20,
) -> dict:
    """Measures REAL end-to-end latency (PyVi + Tok + GPU Forward + Routing + Conditional Stage 2)."""
    phobert_model.eval()
    pac_model.eval()
    xlmr_model.eval()

    # Warmup all components
    for txt in raw_texts[:warmup_rows]:
        seg = ViTokenizer.tokenize(txt)
        enc1 = phobert_tok(seg, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
        enc2 = xlmr_tok(txt, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = phobert_model(enc1["input_ids"].to(device), enc1["attention_mask"].to(device))
            _ = pac_model(enc1["input_ids"].to(device), enc1["attention_mask"].to(device))
            _ = xlmr_model(enc2["input_ids"].to(device), enc2["attention_mask"].to(device))
    torch.cuda.synchronize()

    # --- MODE 1: Streaming Online Single-Request (batch_size = 1) over `stream_rows` ---
    subset = raw_texts[:stream_rows]
    streaming = {}

    def summarize_ms(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean_ms": round(float(arr.mean()), 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
        }

    # 1a. PhoBERT-linear streaming
    tot_ms, cpu_ms, gpu_ms = [], [], []
    for txt in subset:
        t0 = time.perf_counter()
        seg = ViTokenizer.tokenize(txt)
        enc = phobert_tok(seg, truncation=True, max_length=256, return_tensors="pt")
        t1_cpu = time.perf_counter()
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p1 = phobert_model(ids, mask)["main"].float().softmax(-1)
        _ = int(p1.argmax(-1).item())
        torch.cuda.synchronize()
        t2_end = time.perf_counter()
        cpu_ms.append((t1_cpu - t0) * 1000)
        gpu_ms.append((t2_end - t1_cpu) * 1000)
        tot_ms.append((t2_end - t0) * 1000)
    streaming["phobert_linear"] = {"total": summarize_ms(tot_ms), "cpu_pyvi_tok": summarize_ms(cpu_ms), "gpu_forward": summarize_ms(gpu_ms)}

    # 1b. Adapted PAC streaming (pad short inputs to min_len=5 for CNN kernel_size=5)
    tot_ms = []
    pad_id = phobert_tok.pad_token_id if phobert_tok.pad_token_id is not None else 1
    for txt in subset:
        t0 = time.perf_counter()
        seg = ViTokenizer.tokenize(txt)
        enc = phobert_tok(seg, truncation=True, max_length=256, return_tensors="pt")
        ids, mask = enc["input_ids"], enc["attention_mask"]
        if ids.shape[1] < 5:
            pad_len = 5 - ids.shape[1]
            ids = torch.cat([ids, torch.full((1, pad_len), pad_id, dtype=ids.dtype)], dim=1)
            mask = torch.cat([mask, torch.zeros((1, pad_len), dtype=mask.dtype)], dim=1)
        ids, mask = ids.to(device), mask.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p1 = pac_model(ids, mask)["main"].float().softmax(-1)
        _ = int(p1.argmax(-1).item())
        torch.cuda.synchronize()
        tot_ms.append((time.perf_counter() - t0) * 1000)
    streaming["phobert_pac"] = {"total": summarize_ms(tot_ms)}

    # 1c. XLM-R-large streaming
    tot_ms, cpu_ms, gpu_ms = [], [], []
    for txt in subset:
        t0 = time.perf_counter()
        enc = xlmr_tok(txt, truncation=True, max_length=256, return_tensors="pt")
        t1_cpu = time.perf_counter()
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p2 = xlmr_model(ids, mask)["main"].float().softmax(-1)
        _ = int(p2.argmax(-1).item())
        torch.cuda.synchronize()
        t2_end = time.perf_counter()
        cpu_ms.append((t1_cpu - t0) * 1000)
        gpu_ms.append((t2_end - t1_cpu) * 1000)
        tot_ms.append((t2_end - t0) * 1000)
    streaming["xlmr_large_linear"] = {"total": summarize_ms(tot_ms), "cpu_tok": summarize_ms(cpu_ms), "gpu_forward": summarize_ms(gpu_ms)}

    # 1d. True Online Cascade (tau10 and tau20) streaming
    for label, thr in (("online_cascade_tau10", tau10), ("online_cascade_tau20", tau20)):
        tot_ms, esc_count = [], 0
        for txt in subset:
            t0 = time.perf_counter()
            seg = ViTokenizer.tokenize(txt)
            enc1 = phobert_tok(seg, truncation=True, max_length=256, return_tensors="pt")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p1 = phobert_model(enc1["input_ids"].to(device), enc1["attention_mask"].to(device))["main"].float().softmax(-1)
            p1_np = p1.cpu().numpy()
            ent = float(-(p1_np * np.log(np.clip(p1_np, 1e-12, 1.0))).sum())
            if ent >= thr:
                esc_count += 1
                enc2 = xlmr_tok(txt, truncation=True, max_length=256, return_tensors="pt")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p2 = xlmr_model(enc2["input_ids"].to(device), enc2["attention_mask"].to(device))["main"].float().softmax(-1)
                p2_np = p2.cpu().numpy()
                _ = int((0.5 * temp_scale(p1_np, t1) + 0.5 * temp_scale(p2_np, t2)).argmax())
            else:
                _ = int(p1_np.argmax())
            torch.cuda.synchronize()
            tot_ms.append((time.perf_counter() - t0) * 1000)
        streaming[label] = {
            "total": summarize_ms(tot_ms),
            "realized_escalation_rate": round(esc_count / len(subset), 4),
        }

    # 1e. Full Ensemble 100% streaming
    tot_ms = []
    for txt in subset:
        t0 = time.perf_counter()
        seg = ViTokenizer.tokenize(txt)
        enc1 = phobert_tok(seg, truncation=True, max_length=256, return_tensors="pt")
        enc2 = xlmr_tok(txt, truncation=True, max_length=256, return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p1 = phobert_model(enc1["input_ids"].to(device), enc1["attention_mask"].to(device))["main"].float().softmax(-1)
            p2 = xlmr_model(enc2["input_ids"].to(device), enc2["attention_mask"].to(device))["main"].float().softmax(-1)
        _ = int((0.5 * p1 + 0.5 * p2).argmax(-1).item())
        torch.cuda.synchronize()
        tot_ms.append((time.perf_counter() - t0) * 1000)
    streaming["full_ensemble_100pct"] = {"total": summarize_ms(tot_ms)}

    # --- MODE 2: Batched End-to-End Production Pipeline (ALL 2,122 TEST rows) ---
    n_all = len(raw_texts)
    batched = {}

    # Stage 1 PyVi + PhoBERT tok + GPU forward
    t0 = time.perf_counter()
    seg_all = [ViTokenizer.tokenize(t) for t in raw_texts]
    t_pyvi = time.perf_counter() - t0
    t0 = time.perf_counter()
    enc1_all = phobert_tok(seg_all, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
    t_tok1 = time.perf_counter() - t0
    ds1 = TensorDataset(enc1_all["input_ids"].long(), enc1_all["attention_mask"].long())
    p1_all, t_gpu1 = infer_probs(phobert_model, ds1, 64, device)
    batched["phobert_linear"] = {
        "pyvi_sec": round(t_pyvi, 3), "tok_sec": round(t_tok1, 3), "gpu_sec": round(t_gpu1, 3),
        "total_e2e_sec": round(t_pyvi + t_tok1 + t_gpu1, 3),
        "e2e_ms_per_row": round((t_pyvi + t_tok1 + t_gpu1) * 1000 / n_all, 3),
        "gpu_only_ms_per_row": round(t_gpu1 * 1000 / n_all, 3),
    }

    # XLM-R 100% E2E
    t0 = time.perf_counter()
    enc2_all = xlmr_tok(raw_texts, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
    t_tok2_all = time.perf_counter() - t0
    ds2_all = TensorDataset(enc2_all["input_ids"].long(), enc2_all["attention_mask"].long())
    _, t_gpu2_all = infer_probs(xlmr_model, ds2_all, 32, device)
    batched["xlmr_large_linear"] = {
        "tok_sec": round(t_tok2_all, 3), "gpu_sec": round(t_gpu2_all, 3),
        "total_e2e_sec": round(t_tok2_all + t_gpu2_all, 3),
        "e2e_ms_per_row": round((t_tok2_all + t_gpu2_all) * 1000 / n_all, 3),
        "gpu_only_ms_per_row": round(t_gpu2_all * 1000 / n_all, 3),
    }

    # Real conditional Batched Online Cascade (tau10 and tau20)
    for label, thr in (("online_cascade_tau10", tau10), ("online_cascade_tau20", tau20)):
        t0 = time.perf_counter()
        ent_all = shannon_entropy(p1_all)
        esc_idx = np.flatnonzero(ent_all >= thr)
        esc_texts = [raw_texts[i] for i in esc_idx]
        t_route = time.perf_counter() - t0
        t0 = time.perf_counter()
        enc2_sub = xlmr_tok(esc_texts, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
        t_tok2_sub = time.perf_counter() - t0
        ds2_sub = TensorDataset(enc2_sub["input_ids"].long(), enc2_sub["attention_mask"].long())
        _, t_gpu2_sub = infer_probs(xlmr_model, ds2_sub, 32, device)
        tot_e2e = t_pyvi + t_tok1 + t_gpu1 + t_route + t_tok2_sub + t_gpu2_sub
        tot_gpu = t_gpu1 + t_gpu2_sub
        batched[label] = {
            "realized_escalation_rows": int(len(esc_idx)),
            "realized_escalation_rate": round(len(esc_idx) / n_all, 4),
            "stage1_pyvi_tok_sec": round(t_pyvi + t_tok1, 3),
            "stage1_gpu_sec": round(t_gpu1, 3),
            "routing_sec": round(t_route, 4),
            "stage2_tok_sec": round(t_tok2_sub, 3),
            "stage2_gpu_sec": round(t_gpu2_sub, 3),
            "total_e2e_sec": round(tot_e2e, 3),
            "e2e_ms_per_row": round(tot_e2e * 1000 / n_all, 3),
            "gpu_only_ms_per_row": round(tot_gpu * 1000 / n_all, 3),
        }

    ens_e2e = t_pyvi + t_tok1 + t_gpu1 + t_tok2_all + t_gpu2_all
    ens_gpu = t_gpu1 + t_gpu2_all
    batched["full_ensemble_100pct"] = {
        "total_e2e_sec": round(ens_e2e, 3),
        "e2e_ms_per_row": round(ens_e2e * 1000 / n_all, 3),
        "gpu_only_ms_per_row": round(ens_gpu * 1000 / n_all, 3),
    }

    return {
        "hardware": torch.cuda.get_device_name(),
        "streaming_batch1_500_rows": streaming,
        "batched_e2e_2122_rows": batched,
        "speedups": {
            "streaming_tau20_vs_full_ensemble": round(streaming["full_ensemble_100pct"]["total"]["mean_ms"] / streaming["online_cascade_tau20"]["total"]["mean_ms"], 2),
            "streaming_tau20_vs_xlmr_only": round(streaming["xlmr_large_linear"]["total"]["mean_ms"] / streaming["online_cascade_tau20"]["total"]["mean_ms"], 2),
            "batched_e2e_tau20_vs_full_ensemble": round(batched["full_ensemble_100pct"]["total_e2e_sec"] / batched["online_cascade_tau20"]["total_e2e_sec"], 2),
            "batched_gpu_only_tau20_vs_full_ensemble": round(batched["full_ensemble_100pct"]["gpu_only_ms_per_row"] / batched["online_cascade_tau20"]["gpu_only_ms_per_row"], 2),
        },
    }


@torch.inference_mode()
def infer_probs(model, dataset: TensorDataset, batch_size: int, device: torch.device) -> tuple[np.ndarray, float]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    out_list = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ids, mask in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids.to(device, non_blocking=True), mask.to(device, non_blocking=True))["main"]
        out_list.append(out.float().softmax(dim=-1).cpu().numpy())
    torch.cuda.synchronize()
    return np.concatenate(out_list, axis=0), time.perf_counter() - t0


def encode_texts(texts: list[str], tokenizer, max_length: int) -> TensorDataset:
    enc = tokenizer(texts, truncation=True, padding="max_length", max_length=max_length, return_tensors="pt")
    return TensorDataset(enc["input_ids"].long(), enc["attention_mask"].long())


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
        "configs/cascade_online_e2e_v2.json": sha256(CONFIG_PATH),
        cfg["protocol_path"]: sha256(ROOT / cfg["protocol_path"]),
        "tools/evaluate_cascade_online_e2e_v2_20261123.py": sha256(Path(__file__)),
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

    # 1. Load datasets
    dev_rows = [json.loads(l) for l in (ROOT / cfg["datasets"]["vicorp_dev_view"]["path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_rows.sort(key=lambda r: r["row_id"])
    vicorp_dev_gold = np.asarray([r["main_label"] for r in dev_rows], dtype=np.int64)
    vicorp_dev_groups = [r["group_id"] for r in dev_rows]

    with open(ROOT / cfg["datasets"]["vicorp_test_raw"]["path"], encoding="utf-8-sig", newline="") as f:
        test_csv = list(csv.DictReader(f))
    vicorp_test_raw = [r["review"] for r in test_csv]
    vicorp_test_seg = [ViTokenizer.tokenize(t) for t in vicorp_test_raw]
    vicorp_test_gold = np.asarray([VICORP_MAP[r["category"].strip()] for r in test_csv], dtype=np.int64)
    vicorp_test_groups = [text_id(text_key(t, "nfc_lower")) for t in vicorp_test_raw]

    with open(ROOT / cfg["datasets"]["victsd_test_raw"]["path"], encoding="utf-8-sig", newline="") as f:
        victsd_csv = list(csv.DictReader(f))
    victsd_test_raw = [r["Comment"] for r in victsd_csv]
    victsd_test_seg = [ViTokenizer.tokenize(t) for t in victsd_test_raw]
    victsd_test_gold = np.asarray([int(r["Toxicity"]) for r in victsd_csv], dtype=np.int64)

    with open(ROOT / cfg["datasets"]["seahatecheck_annotated_raw"]["path"], encoding="utf-8-sig", newline="") as f:
        ann_lookup = {}
        for r in csv.DictReader(f):
            key = (r["t_id_full"].strip(), r["p_target"].strip(), r["p_value"].strip())
            unnat = float(r["unnatural_count"]) if r["unnatural_count"].strip() else 0.0
            ctx = float(r["context_count"]) if r["context_count"].strip() else 0.0
            nons = float(r["count_sentiment_nonsensical"]) if r["count_sentiment_nonsensical"].strip() else 0.0
            ann_lookup[key] = (unnat == 0.0 and ctx == 0.0 and nons == 0.0 and r["sentiment_majority"].strip() == r["t_gold"].strip())
    with open(ROOT / cfg["datasets"]["seahatecheck_all_raw"]["path"], encoding="utf-8-sig", newline="") as f:
        shc_records = []
        for r in csv.DictReader(f):
            t = r["c_testcase"].strip()
            if not t:
                continue
            key = (r["t_id_full"].strip(), r["p_target"].strip(), r["p_value"].strip())
            shc_records.append({
                "text": t,
                "t_function": r["t_function"].strip(),
                "gold": 1 if r["t_gold"].strip() == "hateful" else 0,
                "verified": bool(ann_lookup.get(key, False)),
            })
    shc_verified_idx = [i for i, r in enumerate(shc_records) if r["verified"]]
    shc_ver_raw = [shc_records[i]["text"] for i in shc_verified_idx]
    shc_ver_seg = [ViTokenizer.tokenize(t) for t in shc_ver_raw]
    shc_ver_gold = np.asarray([shc_records[i]["gold"] for i in shc_verified_idx], dtype=np.int64)
    shc_ver_funcs = [shc_records[i]["t_function"] for i in shc_verified_idx]

    print("Encoding splits for Exp 2A (ViCorp) and Exp 2B (Matched ViHSD M0/MT/MS/MTS/TPerm/SRand)...", flush=True)
    ds_pho256 = {
        "vicorp_test": encode_texts(vicorp_test_seg, phobert_tok, 256),
        "victsd_test": encode_texts(victsd_test_seg, phobert_tok, 256),
        "shc_ver": encode_texts(shc_ver_seg, phobert_tok, 256),
    }
    ds_xlmr256 = {
        "vicorp_test": encode_texts(vicorp_test_raw, xlmr_tok, 256),
        "victsd_test": encode_texts(victsd_test_raw, xlmr_tok, 256),
        "shc_ver": encode_texts(shc_ver_raw, xlmr_tok, 256),
    }
    ds_pho128 = {
        "vicorp_test": encode_texts(vicorp_test_seg, phobert_tok, 128),
        "victsd_test": encode_texts(victsd_test_seg, phobert_tok, 128),
        "shc_ver": encode_texts(shc_ver_seg, phobert_tok, 128),
    }

    # 2. Load ViCorp models & infer on TEST / ViCTSD / SEAHateCheck-ver (+ save seed 42 models for true E2E latency)
    vicorp_probs = defaultdict(lambda: defaultdict(dict))
    seed42_models = {}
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
            vicorp_probs[arm]["vicorp_dev"][s] = np.asarray([r["probabilities"] for r in recs], dtype=np.float64)

            model = build_vicorp_model(base, base_arm, s).to(device)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            ds_map = ds_xlmr256 if is_xlmr else ds_pho256
            bsize = 32 if is_xlmr else 64
            for sname in ("vicorp_test", "victsd_test", "shc_ver"):
                vicorp_probs[arm][sname][s], _ = infer_probs(model, ds_map[sname], bsize, device)
            if s == 42 and arm in ("phobert_linear", "phobert_pac", "xlmr_large_linear"):
                seed42_models[arm] = model
            else:
                del model
                torch.cuda.empty_cache()
            print(f"Loaded & inferred ViCorp {arm} seed {s}", flush=True)

    # 3. Determine fixed DEV thresholds & temperatures per seed (ZERO test quantile usage)
    dev_thresholds = {}
    dev_t1, dev_t2 = {}, {}
    for s in SEEDS:
        p1_d = vicorp_probs["phobert_linear"]["vicorp_dev"][s]
        p2_d = vicorp_probs["xlmr_large_linear"]["vicorp_dev"][s]
        ent_d = shannon_entropy(p1_d)
        mconf_d = 1.0 - p1_d.max(axis=1)
        dev_t1[s] = fit_temperature_nll(p1_d, vicorp_dev_gold)
        dev_t2[s] = fit_temperature_nll(p2_d, vicorp_dev_gold)
        dev_thresholds[s] = {
            "entropy_tau10": float(np.quantile(ent_d, 0.90)),
            "entropy_tau20": float(np.quantile(ent_d, 0.80)),
            "maxprob_gamma10": float(np.quantile(mconf_d, 0.90)),
            "maxprob_gamma20": float(np.quantile(mconf_d, 0.80)),
            "dev_T1": round(dev_t1[s], 4),
            "dev_T2": round(dev_t2[s], 4),
        }

    # 4. Run TRUE END-TO-END LATENCY BENCHMARK on RTX 5060 Ti using seed 42 models!
    print("Running true end-to-end streaming (batch=1) and batched (2,122 rows) latency benchmark...", flush=True)
    e2e_latency = benchmark_true_e2e_latency(
        vicorp_test_raw,
        seed42_models["phobert_linear"],
        seed42_models["phobert_pac"],
        seed42_models["xlmr_large_linear"],
        phobert_tok,
        xlmr_tok,
        dev_thresholds[42]["entropy_tau10"],
        dev_thresholds[42]["entropy_tau20"],
        dev_t1[42],
        dev_t2[42],
        device,
        stream_rows=cfg["online_latency_sample_rows"],
        warmup_rows=cfg["online_latency_warmup_rows"],
    )
    seed42_models.clear()
    torch.cuda.empty_cache()

    # 5. Evaluate all ONLINE fixed-threshold arms on ViCorp TEST, ViCTSD TEST, SEAHateCheck-ver
    online_arms = defaultdict(lambda: defaultdict(dict))
    realized_rates = defaultdict(lambda: defaultdict(list))
    for sname in ("vicorp_test", "victsd_test", "shc_ver"):
        for s in SEEDS:
            p1 = vicorp_probs["phobert_linear"][sname][s]
            p2 = vicorp_probs["xlmr_large_linear"][sname][s]
            online_arms["phobert_linear"][sname][s] = p1
            online_arms["phobert_pac"][sname][s] = vicorp_probs["phobert_pac"][sname][s]
            online_arms["student_kd"][sname][s] = vicorp_probs["student_kd"][sname][s]
            online_arms["xlmr_large_linear"][sname][s] = p2
            online_arms["full_ensemble_uncal"][sname][s] = 0.5 * p1 + 0.5 * p2
            online_arms["full_ensemble_devfitT"][sname][s] = 0.5 * temp_scale(p1, dev_t1[s]) + 0.5 * temp_scale(p2, dev_t2[s])
            realized_rates["phobert_linear"][sname].append(0.0)
            realized_rates["phobert_pac"][sname].append(0.0)
            realized_rates["student_kd"][sname].append(0.0)
            realized_rates["xlmr_large_linear"][sname].append(1.0)
            realized_rates["full_ensemble_uncal"][sname].append(1.0)
            realized_rates["full_ensemble_devfitT"][sname].append(1.0)

            for name, r_mode, thr_val, f_mode in (
                ("online_random_bernoulli20_devfitT", "bernoulli", 0.20, "avg_devfitT"),
                ("online_maxprob_replace_tau10", "1_minus_conf", dev_thresholds[s]["maxprob_gamma10"], "replace"),
                ("online_maxprob_replace_tau20", "1_minus_conf", dev_thresholds[s]["maxprob_gamma20"], "replace"),
                ("online_maxprob_devfitT_tau20", "1_minus_conf", dev_thresholds[s]["maxprob_gamma20"], "avg_devfitT"),
                ("online_entropy_replace_tau20", "entropy", dev_thresholds[s]["entropy_tau20"], "replace"),
                ("online_entropy_uncal_tau20", "entropy", dev_thresholds[s]["entropy_tau20"], "avg_uncal"),
                ("online_entropy_softT2_tau10", "entropy", dev_thresholds[s]["entropy_tau10"], "avg_softT2"),
                ("online_entropy_softT2_tau20", "entropy", dev_thresholds[s]["entropy_tau20"], "avg_softT2"),
                ("online_entropy_devfitT_tau10", "entropy", dev_thresholds[s]["entropy_tau10"], "avg_devfitT"),
                ("online_entropy_devfitT_tau20", "entropy", dev_thresholds[s]["entropy_tau20"], "avg_devfitT"),
            ):
                out_p, rate = apply_online_threshold_cascade(
                    p1, p2, r_mode, thr_val, f_mode, dev_t1[s], dev_t2[s], random_seed=10000 + s
                )
                online_arms[name][sname][s] = out_p
                realized_rates[name][sname].append(rate)

    online_test_rows = []
    for arm_name in (
        "phobert_linear", "phobert_pac", "student_kd", "xlmr_large_linear",
        "online_random_bernoulli20_devfitT",
        "online_maxprob_replace_tau10", "online_maxprob_replace_tau20", "online_maxprob_devfitT_tau20",
        "online_entropy_replace_tau20", "online_entropy_uncal_tau20",
        "online_entropy_softT2_tau10", "online_entropy_softT2_tau20",
        "online_entropy_devfitT_tau10", "online_entropy_devfitT_tau20",
        "full_ensemble_uncal", "full_ensemble_devfitT",
    ):
        ms = [extended_metrics(vicorp_test_gold, online_arms[arm_name]["vicorp_test"][s]) for s in SEEDS]
        online_test_rows.append({
            "system": arm_name,
            "realized_stage2_rate_mean": round(statistics.mean(realized_rates[arm_name]["vicorp_test"]), 4),
            "realized_stage2_rate_sd": round(statistics.stdev(realized_rates[arm_name]["vicorp_test"]), 4),
            "macro_f1_mean": round(statistics.mean(x["macro_f1"] for x in ms), 6),
            "macro_f1_sd": round(statistics.stdev(x["macro_f1"] for x in ms), 6),
            "clean_f1_mean": round(statistics.mean(x["clean_f1"] for x in ms), 6),
            "off_f1_mean": round(statistics.mean(x["off_f1"] for x in ms), 6),
            "hate_f1_mean": round(statistics.mean(x["hate_f1"] for x in ms), 6),
            "clean_fpr_mean": round(statistics.mean(x["clean_fpr"] for x in ms), 6),
            "ece_15_mean": round(statistics.mean(x["ece_15_bins"] for x in ms), 6),
            "ece_15_sd": round(statistics.stdev(x["ece_15_bins"] for x in ms), 6),
            "brier_mean": round(statistics.mean(x["brier"] for x in ms), 6),
            "nll_mean": round(statistics.mean(x["nll"] for x in ms), 6),
        })

    # Out-of-domain online escalation shift & performance (ViCorp DEV threshold -> ViCTSD TEST & SEAHateCheck-vi)
    ood_online_shift = []
    for arm_name in (
        "phobert_linear", "xlmr_large_linear",
        "online_maxprob_replace_tau20", "online_entropy_replace_tau20",
        "online_entropy_devfitT_tau10", "online_entropy_devfitT_tau20",
        "full_ensemble_devfitT",
    ):
        victsd_f1s = [float(f1_score(victsd_test_gold, (online_arms[arm_name]["victsd_test"][s].argmax(axis=1) >= 1).astype(int), average="macro")) for s in SEEDS]
        shc_strict = [float(f1_score(shc_ver_gold, (online_arms[arm_name]["shc_ver"][s].argmax(axis=1) == 2).astype(int), average="macro")) for s in SEEDS]
        shc_any = [float(f1_score(shc_ver_gold, (online_arms[arm_name]["shc_ver"][s].argmax(axis=1) >= 1).astype(int), average="macro")) for s in SEEDS]
        shc_auroc = [float(roc_auc_score(shc_ver_gold, 1.0 - online_arms[arm_name]["shc_ver"][s][:, 0])) for s in SEEDS]
        ood_online_shift.append({
            "system": arm_name,
            "vicorp_test_esc_rate": round(statistics.mean(realized_rates[arm_name]["vicorp_test"]), 4),
            "victsd_test_esc_rate": round(statistics.mean(realized_rates[arm_name]["victsd_test"]), 4),
            "victsd_test_any_harm_mf1": round(statistics.mean(victsd_f1s), 6),
            "shc_ver_esc_rate": round(statistics.mean(realized_rates[arm_name]["shc_ver"]), 4),
            "shc_ver_strict_hate_mf1": round(statistics.mean(shc_strict), 6),
            "shc_ver_any_harm_mf1": round(statistics.mean(shc_any), 6),
            "shc_ver_auroc_harm": round(statistics.mean(shc_auroc), 6),
        })

    # Paired bootstrap contrasts on BOTH Macro-F1 and ECE-15
    online_contrasts = {}
    for cand, ctrl in (
        ("online_entropy_devfitT_tau10", "phobert_linear"),
        ("online_entropy_devfitT_tau20", "phobert_linear"),
        ("online_entropy_devfitT_tau20", "student_kd"),
        ("online_entropy_devfitT_tau20", "phobert_pac"),
        ("online_entropy_devfitT_tau20", "online_random_bernoulli20_devfitT"),
        ("online_entropy_devfitT_tau20", "online_maxprob_replace_tau20"),
        ("online_entropy_devfitT_tau20", "online_entropy_replace_tau20"),
        ("online_entropy_devfitT_tau20", "online_maxprob_devfitT_tau20"),
        ("online_entropy_devfitT_tau20", "xlmr_large_linear"),
        ("online_entropy_devfitT_tau20", "full_ensemble_uncal"),
        ("online_entropy_devfitT_tau20", "full_ensemble_devfitT"),
        ("online_maxprob_replace_tau20", "phobert_linear"),
        ("online_entropy_replace_tau20", "phobert_linear"),
        ("online_entropy_softT2_tau20", "phobert_linear"),
    ):
        online_contrasts[f"{cand}__vs__{ctrl}"] = paired_cluster_bootstrap_f1_and_ece(
            vicorp_test_gold, vicorp_test_groups,
            online_arms[cand]["vicorp_test"], online_arms[ctrl]["vicorp_test"],
            cfg["bootstrap_replicates"], cfg["bootstrap_seed"],
        )

    # Full-range AURC@[0,1], pAURC@[0.5,1], and online DEV-threshold abstention
    abstention_v2 = compute_full_and_partial_aurc(
        vicorp_dev_gold, vicorp_test_gold,
        vicorp_probs["phobert_linear"]["vicorp_dev"], vicorp_probs["xlmr_large_linear"]["vicorp_dev"],
        vicorp_probs["phobert_linear"]["vicorp_test"], vicorp_probs["xlmr_large_linear"]["vicorp_test"],
        {s: dev_thresholds[s]["entropy_tau20"] for s in SEEDS},
        dev_t1, dev_t2,
    )

    # 6. EXP 2B: Matched Factorial Auxiliary Control on SEAHateCheck-vi, ViCTSD TEST, ViCorp TEST (18 frozen ViHSD checkpoints)
    print("Running Exp 2B: 18 matched ViHSD checkpoints (M0/MT/MS/MTS/TPerm/SRand) on SEAHateCheck-vi & external TEST...", flush=True)
    aux_probs = defaultdict(lambda: defaultdict(dict))
    for arm, pat in AUX_ARMS.items():
        for s in SEEDS:
            ckpt = ROOT / pat.format(s=s)
            tracked_hashes[str(ckpt.relative_to(ROOT))] = sha256(ckpt)
            model = JournalPAC(vihsd_cfg, "multitask").to(device)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            for sname in ("shc_ver", "victsd_test", "vicorp_test"):
                aux_probs[arm][sname][s], _ = infer_probs(model, ds_pho128[sname], 64, device)
            del model
            torch.cuda.empty_cache()
        print(f"Completed matched ViHSD arm: {arm}", flush=True)

    # Summarize Exp 2B overall + key functional categories on SEAHateCheck-vi (3,165 verified)
    key_funcs = ("ident_neutral_nh", "ident_pos_nh", "profanity_nh", "counter_quote_nh", "counter_ref_nh", "derog_impl_h", "negate_pos_h", "threat_dir_h")
    aux_shc_summary = []
    aux_func_detail = []
    for arm in AUX_ARMS:
        strict_f1s, any_f1s, aurocs, victsd_f1s, vicorp_3c_f1s, vicorp_bin_f1s = [], [], [], [], [], []
        fn_strict = defaultdict(list)
        fn_any = defaultdict(list)
        for s in SEEDS:
            p = aux_probs[arm]["shc_ver"][s]
            pred3 = p.argmax(axis=1)
            ps, ph = (pred3 == 2).astype(int), (pred3 >= 1).astype(int)
            strict_f1s.append(float(f1_score(shc_ver_gold, ps, average="macro")))
            any_f1s.append(float(f1_score(shc_ver_gold, ph, average="macro")))
            aurocs.append(float(roc_auc_score(shc_ver_gold, 1.0 - p[:, 0])))
            for fn in sorted(set(shc_ver_funcs)):
                idx = np.asarray([f == fn for f in shc_ver_funcs], dtype=bool)
                fn_strict[fn].append(float((ps[idx] == shc_ver_gold[idx]).mean()))
                fn_any[fn].append(float((ph[idx] == shc_ver_gold[idx]).mean()))

            pv = aux_probs[arm]["victsd_test"][s]
            victsd_f1s.append(float(f1_score(victsd_test_gold, (pv.argmax(axis=1) >= 1).astype(int), average="macro")))
            pc = aux_probs[arm]["vicorp_test"][s]
            vicorp_3c_f1s.append(float(basic_metrics(vicorp_test_gold, pc.argmax(axis=1))["macro_f1"]))
            vicorp_bin_f1s.append(float(f1_score((vicorp_test_gold > 0).astype(int), (pc.argmax(axis=1) > 0).astype(int), average="macro")))

        row = {
            "arm": arm,
            "shc_strict_hate_mf1_mean": round(statistics.mean(strict_f1s), 6),
            "shc_strict_hate_mf1_sd": round(statistics.stdev(strict_f1s), 6),
            "shc_any_harm_mf1_mean": round(statistics.mean(any_f1s), 6),
            "shc_any_harm_mf1_sd": round(statistics.stdev(any_f1s), 6),
            "shc_auroc_harm_mean": round(statistics.mean(aurocs), 6),
            "victsd_test_any_harm_mf1_mean": round(statistics.mean(victsd_f1s), 6),
            "vicorp_test_3class_mf1_mean": round(statistics.mean(vicorp_3c_f1s), 6),
            "vicorp_test_binary_mf1_mean": round(statistics.mean(vicorp_bin_f1s), 6),
        }
        for kf in key_funcs:
            row[f"acc_any_{kf}"] = round(statistics.mean(fn_any[kf]), 4)
        aux_shc_summary.append(row)
        for fn in sorted(fn_any):
            idx = np.asarray([f == fn for f in shc_ver_funcs], dtype=bool)
            aux_func_detail.append({
                "arm": arm, "t_function": fn, "rows": int(idx.sum()), "gold_hateful": int(shc_ver_gold[idx][0]),
                "acc_strict_mean": round(statistics.mean(fn_strict[fn]), 4),
                "acc_any_mean": round(statistics.mean(fn_any[fn]), 4),
            })

    # Paired seed-level contrasts for matched ViHSD auxiliary controls on SEAHateCheck-vi
    aux_by_arm = {r["arm"]: r for r in aux_shc_summary}
    aux_paired_contrasts = []
    for cand, ctrl in (("mt", "m0"), ("ms", "m0"), ("mts", "m0"), ("mt", "tperm"), ("ms", "srand"), ("mts", "mt"), ("mts", "ms")):
        d_strict, d_any, d_auroc, d_id_neut, d_id_pos, d_prof, d_cnt_q, d_impl = [], [], [], [], [], [], [], []
        for s in SEEDS:
            pc, pb = aux_probs[cand]["shc_ver"][s], aux_probs[ctrl]["shc_ver"][s]
            c_s, b_s = (pc.argmax(axis=1) == 2).astype(int), (pb.argmax(axis=1) == 2).astype(int)
            c_a, b_a = (pc.argmax(axis=1) >= 1).astype(int), (pb.argmax(axis=1) >= 1).astype(int)
            d_strict.append(float(f1_score(shc_ver_gold, c_s, average="macro") - f1_score(shc_ver_gold, b_s, average="macro")))
            d_any.append(float(f1_score(shc_ver_gold, c_a, average="macro") - f1_score(shc_ver_gold, b_a, average="macro")))
            d_auroc.append(float(roc_auc_score(shc_ver_gold, 1.0 - pc[:, 0]) - roc_auc_score(shc_ver_gold, 1.0 - pb[:, 0])))
            for fn, store in (
                ("ident_neutral_nh", d_id_neut), ("ident_pos_nh", d_id_pos),
                ("profanity_nh", d_prof), ("counter_quote_nh", d_cnt_q), ("derog_impl_h", d_impl),
            ):
                idx = np.asarray([f == fn for f in shc_ver_funcs], dtype=bool)
                store.append(float((c_a[idx] == shc_ver_gold[idx]).mean() - (b_a[idx] == shc_ver_gold[idx]).mean()))
        aux_paired_contrasts.append({
            "contrast": f"{cand}_minus_{ctrl}",
            "d_strict_mf1_mean": round(statistics.mean(d_strict), 6),
            "d_strict_mf1_sd": round(statistics.stdev(d_strict), 6),
            "strict_pos_seeds": sum(v > 0 for v in d_strict),
            "d_any_mf1_mean": round(statistics.mean(d_any), 6),
            "d_any_mf1_sd": round(statistics.stdev(d_any), 6),
            "any_pos_seeds": sum(v > 0 for v in d_any),
            "d_auroc_mean": round(statistics.mean(d_auroc), 6),
            "d_ident_neutral_nh": round(statistics.mean(d_id_neut), 4),
            "d_ident_pos_nh": round(statistics.mean(d_id_pos), 4),
            "d_profanity_nh": round(statistics.mean(d_prof), 4),
            "d_counter_quote_nh": round(statistics.mean(d_cnt_q), 4),
            "d_derog_impl_h": round(statistics.mean(d_impl), 4),
        })

    # Verify tracked inputs unchanged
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
        "online_vicorp_test_arms": online_test_rows,
        "online_ood_escalation_shift": ood_online_shift,
        "online_vicorp_test_contrasts_f1_and_ece": online_contrasts,
        "true_e2e_latency_rtx5060ti": e2e_latency,
        "selective_abstention_aurc_and_online_deferral": abstention_v2,
        "matched_aux_factorial_controls_shc_and_external": aux_shc_summary,
        "matched_aux_paired_contrasts_shc": aux_paired_contrasts,
        "input_sha256": tracked_hashes,
        "disclosures": [
            "ViCorpReviews TEST and ViCTSD TEST were previously evaluated in Protocol 18; Protocol 19 is a post-hoc technical verification, not an independent new holdout",
            "No hyperparameters, thresholds, or temperatures were tuned on TEST; all thresholds/temperatures are strictly computed from DEV quantiles/NLL",
            "Selective abstention metrics report retained-subset AI performance only; human reviewer accuracy and cost on abstained samples are not measured",
            "Matched auxiliary controls (M0/MT/MS/MTS/TPerm/SRand) isolate auxiliary supervision effects within the identical ViHSD multitask architecture and data pool",
        ],
    }

    write_json(analysis_path, payload)

    contrast_rows = [{"contrast": k, **v} for k, v in online_contrasts.items()]
    tables = {
        "online_vicorp_test_arms": online_test_rows,
        "online_ood_escalation_shift": ood_online_shift,
        "online_contrasts_f1_ece": contrast_rows,
        "matched_aux_controls_summary": aux_shc_summary,
        "matched_aux_paired_contrasts": aux_paired_contrasts,
        "matched_aux_shc_22_funcs": aux_func_detail,
    }
    for tname, trows in tables.items():
        write_csv(out_dir / f"{tname}.csv", trows, list(trows[0]))
    save_workbook(out_dir / "Cascade_Online_E2E_V2_20261123.xlsx", tables)

    print("\n=== EXP 2A-1: TRUE ONLINE FIXED-THRESHOLD CASCADE ON VICORP TEST (2,122 rows) ===")
    for r in online_test_rows:
        print(
            f"  {r['system']:34s} | Esc={r['realized_stage2_rate_mean']*100:5.1f}% | "
            f"MF1={r['macro_f1_mean']:.6f}+/-{r['macro_f1_sd']:.6f} | "
            f"OFF={r['off_f1_mean']:.4f}, HATE={r['hate_f1_mean']:.4f} | "
            f"ECE={r['ece_15_mean']:.4f} | NLL={r['nll_mean']:.4f}"
        )
    print("\n=== EXP 2A-1b: ONLINE ESCALATION RATE SHIFT UNDER OOD (ViCTSD TEST & SEAHateCheck-vi) ===")
    for r in ood_online_shift:
        print(
            f"  {r['system']:30s} | Esc(ViCorp={r['vicorp_test_esc_rate']*100:4.1f}%, ViCTSD={r['victsd_test_esc_rate']*100:4.1f}%, SHC={r['shc_ver_esc_rate']*100:4.1f}%) | "
            f"ViCTSD_MF1={r['victsd_test_any_harm_mf1']:.4f} | SHC_Strict={r['shc_ver_strict_hate_mf1']:.4f} | SHC_AUROC={r['shc_ver_auroc_harm']:.4f}"
        )
    print("\n=== EXP 2A-1c: KEY PAIRED CONTRASTS (Macro-F1 & ECE-15 95% Cluster Bootstrap) ===")
    for k, v in online_contrasts.items():
        print(f"  {k:68s} | dMF1={v['mean_delta_macro_f1']:+.6f} {v['ci95_macro_f1']} | dECE={v['mean_delta_ece_15']:+.6f} {v['ci95_ece_15']}")
    print("\n=== EXP 2A-2: TRUE END-TO-END LATENCY ON RTX 5060 TI ===")
    print(json.dumps(e2e_latency, indent=2))
    print("\n=== EXP 2A-3: STANDARD AURC@[0,1] vs pAURC@[0.5,1] & ONLINE DEV-THRESHOLD DEFERRAL ===")
    print(json.dumps(abstention_v2, indent=2))
    print("\n=== EXP 2B: MATCHED FACTORIAL AUX CONTROLS (M0/MT/MS/MTS/TPerm/SRand) ON SEAHATECHECK-VI (3,165) ===")
    for r in aux_shc_summary:
        print(
            f"  {r['arm']:6s} | Strict_MF1={r['shc_strict_hate_mf1_mean']:.4f} | AnyHarm_MF1={r['shc_any_harm_mf1_mean']:.4f} | "
            f"AUROC={r['shc_auroc_harm_mean']:.4f} | ident_neut={r['acc_any_ident_neutral_nh']*100:5.1f}% | "
            f"ident_pos={r['acc_any_ident_pos_nh']*100:5.1f}% | prof_nh={r['acc_any_profanity_nh']*100:5.1f}% | "
            f"counter_q={r['acc_any_counter_quote_nh']*100:5.1f}% | impl_h={r['acc_any_derog_impl_h']*100:5.1f}%"
        )
    print("\n=== EXP 2B-2: MATCHED AUX PAIRED DELTAS (SEAHateCheck-vi) ===")
    for r in aux_paired_contrasts:
        print(
            f"  {r['contrast']:14s} | dStrict={r['d_strict_mf1_mean']:+.4f} ({r['strict_pos_seeds']}/3) | "
            f"dAny={r['d_any_mf1_mean']:+.4f} ({r['any_pos_seeds']}/3) | dAUROC={r['d_auroc_mean']:+.4f} | "
            f"dIdNeut={r['d_ident_neutral_nh']:+.4f} | dIdPos={r['d_ident_pos_nh']:+.4f} | dProf={r['d_profanity_nh']:+.4f}"
        )


if __name__ == "__main__":
    main()
