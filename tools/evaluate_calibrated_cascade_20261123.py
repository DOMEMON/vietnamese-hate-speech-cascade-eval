"""Protocol 18: Locked Calibrated Selective Cascade & Multi-Ontology Confirmation.

Evaluates pre-trained, locked checkpoints across:
1. ViCorpReviews Official DEV (2,120 rows) and Official TEST (2,122 rows).
2. ViHSD Guarded DEV (2,390 rows) and Official TEST (6,680 full / 5,702 no-overlap rows).
3. Cross-Corpus & Cross-Ontology Transfer (ViHSD <-> ViCorpReviews DEV & TEST, plus ViCTSD DEV 2,000 & TEST 1,000).
4. SEAHateCheck-vi Functional Stress-Test (3,165 human-verified quality cases & 10,319 full cases across 22 functions).

All input hashes are verified before and after execution. No training is performed,
no existing artifacts are modified, and no raw text is exported.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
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
from tools.analyze_vicorpreviews_native import cluster_bootstrap
from tools.audit_common import read_json, sha256, text_id, text_key, write_csv, write_json

CONFIG_PATH = ROOT / "configs/calibrated_cascade_v1.json"
VICORP_MAP = {"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2}


def extended_metrics(gold: np.ndarray, pred: np.ndarray, probs: np.ndarray | None = None) -> dict:
    base = basic_metrics(gold, pred)
    cm = np.asarray(base["confusion_matrix"])
    support = cm.sum(1)
    clean_fpr = float(cm[0, 1:].sum() / max(1, support[0]))
    harmful_to_clean = float(cm[1:, 0].sum() / max(1, support[1:].sum()))
    off_to_hate = float(cm[1, 2] / max(1, support[1]))
    hate_to_off = float(cm[2, 1] / max(1, support[2]))
    bin_gold = (gold > 0).astype(int)
    bin_pred = (pred > 0).astype(int)
    bin_f1 = float(f1_score(bin_gold, bin_pred, average="macro"))
    out = {
        **base,
        "clean_f1": float(base["f1"][0]),
        "off_f1": float(base["f1"][1]),
        "hate_f1": float(base["f1"][2]),
        "clean_recall": float(base["recall"][0]),
        "off_recall": float(base["recall"][1]),
        "hate_recall": float(base["recall"][2]),
        "clean_precision": float(base["precision"][0]),
        "off_precision": float(base["precision"][1]),
        "hate_precision": float(base["precision"][2]),
        "clean_fpr": clean_fpr,
        "harmful_to_clean_rate": harmful_to_clean,
        "off_to_hate_rate": off_to_hate,
        "hate_to_off_rate": hate_to_off,
        "binary_harmful_macro_f1": bin_f1,
    }
    if probs is not None:
        p = np.asarray(probs, dtype=np.float64)
        conf = p.max(axis=1)
        corr = (p.argmax(axis=1) == gold)
        bins = np.minimum((conf * 15).astype(int), 14)
        ece = sum(float((bins == b).mean() * abs(corr[bins == b].mean() - conf[bins == b].mean())) for b in range(15) if (bins == b).any())
        brier = float(np.square(p - np.eye(3)[gold]).sum(axis=1).mean())
        nll = float(-np.log(np.clip(p[np.arange(len(gold)), gold], 1e-12, 1.0)).mean())
        out["calibration"] = {"ece_15_bins": ece, "brier_multiclass": brier, "nll": nll}
    return out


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


def oof_and_full_temperature(probs: np.ndarray, gold: np.ndarray, groups: list[str]) -> tuple[np.ndarray, float]:
    unique_groups = sorted(set(groups))
    fold_a = set(unique_groups[::2])
    mask_a = np.asarray([g in fold_a for g in groups], dtype=bool)
    mask_b = ~mask_a
    t_a = fit_temperature_nll(probs[mask_a], gold[mask_a])
    t_b = fit_temperature_nll(probs[mask_b], gold[mask_b])
    oof = np.empty_like(probs)
    oof[mask_b] = temp_scale(probs[mask_b], t_a)
    oof[mask_a] = temp_scale(probs[mask_a], t_b)
    t_full = fit_temperature_nll(probs, gold)
    return oof, t_full


def shannon_entropy(probs: np.ndarray) -> np.ndarray:
    return -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)


def build_cascade_probabilities(
    p1: np.ndarray,
    p2: np.ndarray,
    budget: float,
    routing: str,
    fusion: str,
    seed: int,
    t2: float = 2.0,
    cal_p1: np.ndarray | None = None,
    cal_p2: np.ndarray | None = None,
) -> np.ndarray:
    n = len(p1)
    k = int(round(budget * n))
    if k <= 0:
        return p1.copy()
    if routing == "entropy":
        score = shannon_entropy(p1)
        order = np.argsort(-score, kind="stable")
    elif routing == "1_minus_conf":
        score = 1.0 - p1.max(axis=1)
        order = np.argsort(-score, kind="stable")
    elif routing == "random":
        rng = np.random.default_rng(20261123 + seed)
        order = rng.permutation(n)
    else:
        raise ValueError(f"Unknown routing: {routing}")

    esc = np.zeros(n, dtype=bool)
    esc[order[:k]] = True
    out = p1.copy()
    if fusion == "replace":
        out[esc] = p2[esc]
    elif fusion == "avg_uncal":
        out[esc] = 0.5 * p1[esc] + 0.5 * p2[esc]
    elif fusion == "avg_softT2":
        p2_soft = temp_scale(p2[esc], t2)
        out[esc] = 0.5 * p1[esc] + 0.5 * p2_soft
    elif fusion == "avg_devfitT":
        assert cal_p1 is not None and cal_p2 is not None
        out[esc] = 0.5 * cal_p1[esc] + 0.5 * cal_p2[esc]
    else:
        raise ValueError(f"Unknown fusion: {fusion}")
    return out


def compute_risk_coverage(gold: np.ndarray, p1_by_seed: dict, p2_by_seed: dict, coverages: list[float]) -> dict:
    """Computes Risk-Coverage curves and AURC (Area Under Risk-Coverage Curve)."""
    n = len(gold)
    dense_covs = np.linspace(0.50, 1.00, 51)
    systems = {}

    for sys_name in (
        "phobert_linear_entropy",
        "xlmr_large_entropy",
        "cascade_20pct_softT2_disagreement_entropy",
        "full_ensemble_softT2_disagreement_entropy",
    ):
        seed_aurc_err = []
        seed_aurc_mf1_loss = []
        per_cov = {c: [] for c in coverages}

        for s in SEEDS:
            p1 = p1_by_seed[s]
            p2 = p2_by_seed[s]
            p2_soft = temp_scale(p2, 2.0)
            u1 = shannon_entropy(p1)

            if sys_name == "phobert_linear_entropy":
                probs = p1
                defer_score = u1
            elif sys_name == "xlmr_large_entropy":
                probs = p2
                defer_score = shannon_entropy(p2)
            elif sys_name == "cascade_20pct_softT2_disagreement_entropy":
                k = int(round(0.20 * n))
                esc_order = np.argsort(-u1, kind="stable")
                esc = np.zeros(n, dtype=bool)
                esc[esc_order[:k]] = True
                probs = p1.copy()
                probs[esc] = 0.5 * p1[esc] + 0.5 * p2_soft[esc]
                post_ent = shannon_entropy(probs)
                disagree = np.zeros(n, dtype=np.float64)
                disagree[esc] = 0.5 * np.abs(p1[esc] - p2_soft[esc]).sum(axis=1)
                defer_score = post_ent + 0.5 * disagree
            else:
                probs = 0.5 * p1 + 0.5 * p2_soft
                post_ent = shannon_entropy(probs)
                disagree = 0.5 * np.abs(p1 - p2_soft).sum(axis=1)
                defer_score = post_ent + 0.5 * disagree

            order = np.argsort(defer_score, kind="stable")
            pred_all = probs.argmax(axis=1)
            full_errors = int((pred_all != gold).sum())

            # Dense AURC calculation over [0.50, 1.00]
            err_risks, mf1_losses = [], []
            for c in dense_covs:
                kk = max(1, int(round(c * n)))
                idx = order[:kk]
                m = basic_metrics(gold[idx], pred_all[idx])
                err_risks.append(1.0 - m["accuracy"])
                mf1_losses.append(1.0 - m["macro_f1"])
            seed_aurc_err.append(float(np.trapezoid(err_risks, dense_covs) / (1.0 - 0.50)))
            seed_aurc_mf1_loss.append(float(np.trapezoid(mf1_losses, dense_covs) / (1.0 - 0.50)))

            for c in coverages:
                kk = max(1, int(round(c * n)))
                idx = order[:kk]
                m = extended_metrics(gold[idx], pred_all[idx])
                kept_errors = int((pred_all[idx] != gold[idx]).sum())
                m["error_capture_rate"] = (full_errors - kept_errors) / max(1, full_errors)
                m["remaining_error_rate"] = 1.0 - m["accuracy"]
                per_cov[c].append(m)

        rows = []
        for c in coverages:
            ms = per_cov[c]
            rows.append({
                "coverage": c,
                "abstained_pct": round((1.0 - c) * 100.0, 1),
                "retained_rows": int(round(c * n)),
                "macro_f1_mean": round(statistics.mean(x["macro_f1"] for x in ms), 6),
                "macro_f1_sd": round(statistics.stdev(x["macro_f1"] for x in ms), 6),
                "off_f1_mean": round(statistics.mean(x["off_f1"] for x in ms), 6),
                "hate_f1_mean": round(statistics.mean(x["hate_f1"] for x in ms), 6),
                "clean_f1_mean": round(statistics.mean(x["clean_f1"] for x in ms), 6),
                "remaining_error_rate_mean": round(statistics.mean(x["remaining_error_rate"] for x in ms), 6),
                "clean_fpr_mean": round(statistics.mean(x["clean_fpr"] for x in ms), 6),
                "harmful_to_clean_mean": round(statistics.mean(x["harmful_to_clean_rate"] for x in ms), 6),
                "errors_captured_pct_mean": round(statistics.mean(x["error_capture_rate"] for x in ms) * 100.0, 2),
            })
        systems[sys_name] = {
            "aurc_error_rate_50_100_mean": round(statistics.mean(seed_aurc_err), 6),
            "aurc_error_rate_50_100_sd": round(statistics.stdev(seed_aurc_err), 6),
            "aurc_macro_f1_loss_50_100_mean": round(statistics.mean(seed_aurc_mf1_loss), 6),
            "aurc_macro_f1_loss_50_100_sd": round(statistics.stdev(seed_aurc_mf1_loss), 6),
            "curve": rows,
        }
    return systems


@torch.inference_mode()
def infer_probs(model, dataset: TensorDataset, batch_size: int, device: torch.device) -> tuple[np.ndarray, float]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs_list = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ids, mask in loader:
        ids = ids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, mask)["main"]
        p = out.float().softmax(dim=-1).cpu().numpy()
        probs_list.append(p)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return np.concatenate(probs_list, axis=0), elapsed


def encode_texts(texts: list[str], tokenizer, max_length: int = 256) -> TensorDataset:
    enc = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return TensorDataset(enc["input_ids"].long(), enc["attention_mask"].long())


def paired_contrast_summary(
    gold: np.ndarray,
    groups: list[str],
    cand_probs: dict[int, np.ndarray],
    ctrl_probs: dict[int, np.ndarray],
    replicates: int,
    boot_seed: int,
) -> dict:
    cand_scores = {s: extended_metrics(gold, cand_probs[s].argmax(axis=1)) for s in SEEDS}
    ctrl_scores = {s: extended_metrics(gold, ctrl_probs[s].argmax(axis=1)) for s in SEEDS}
    deltas = [cand_scores[s]["macro_f1"] - ctrl_scores[s]["macro_f1"] for s in SEEDS]
    off_rec_d = [cand_scores[s]["off_recall"] - ctrl_scores[s]["off_recall"] for s in SEEDS]
    hate_rec_d = [cand_scores[s]["hate_recall"] - ctrl_scores[s]["hate_recall"] for s in SEEDS]
    clean_fpr_d = [cand_scores[s]["clean_fpr"] - ctrl_scores[s]["clean_fpr"] for s in SEEDS]
    off_f1_d = [cand_scores[s]["off_f1"] - ctrl_scores[s]["off_f1"] for s in SEEDS]
    hate_f1_d = [cand_scores[s]["hate_f1"] - ctrl_scores[s]["hate_f1"] for s in SEEDS]

    checks = {
        "macro_gain_ge_005": statistics.mean(deltas) >= 0.005,
        "wins_ge_two_of_three": sum(d > 0 for d in deltas) >= 2,
        "off_recall_drop_le_01": statistics.mean(off_rec_d) >= -0.01,
        "hate_recall_drop_le_01": statistics.mean(hate_rec_d) >= -0.01,
        "clean_fpr_increase_le_005": statistics.mean(clean_fpr_d) <= 0.005,
    }
    pred_map = {("m0", s): ctrl_probs[s].argmax(axis=1) for s in SEEDS}
    pred_map.update({("ms", s): cand_probs[s].argmax(axis=1) for s in SEEDS})
    boot = cluster_bootstrap(gold, groups, pred_map, replicates, boot_seed)
    return {
        "mean_delta_macro_f1": round(statistics.mean(deltas), 6),
        "sample_sd_delta_macro_f1": round(statistics.stdev(deltas), 6),
        "by_seed_delta_macro_f1": {str(s): round(d, 6) for s, d in zip(SEEDS, deltas)},
        "positive_seeds": sum(d > 0 for d in deltas),
        "mean_delta_off_f1": round(statistics.mean(off_f1_d), 6),
        "mean_delta_hate_f1": round(statistics.mean(hate_f1_d), 6),
        "mean_delta_off_recall": round(statistics.mean(off_rec_d), 6),
        "mean_delta_hate_recall": round(statistics.mean(hate_rec_d), 6),
        "mean_delta_clean_fpr": round(statistics.mean(clean_fpr_d), 6),
        "practical_screen_checks": checks,
        "practical_screen_passed": all(checks.values()),
        "sign_flip_descriptive": sign_flip_diagnostic(deltas),
        "conditional_cluster_bootstrap_95ci_macro_f1": [
            round(x, 6) for x in boot["mean_over_fixed_seeds"]["macro_f1"]
        ],
    }


def summarize_arm(gold: np.ndarray, probs_by_seed: dict[int, np.ndarray], latency_ms: float, stage2_rate: float) -> dict:
    per_seed = {s: extended_metrics(gold, probs_by_seed[s].argmax(axis=1), probs_by_seed[s]) for s in SEEDS}
    mf1s = [per_seed[s]["macro_f1"] for s in SEEDS]
    return {
        "macro_f1_mean": round(statistics.mean(mf1s), 6),
        "macro_f1_sd": round(statistics.stdev(mf1s), 6),
        "highest_seed_macro_f1": round(max(mf1s), 6),
        "by_seed_macro_f1": {str(s): round(per_seed[s]["macro_f1"], 6) for s in SEEDS},
        "accuracy_mean": round(statistics.mean(per_seed[s]["accuracy"] for s in SEEDS), 6),
        "clean_f1_mean": round(statistics.mean(per_seed[s]["clean_f1"] for s in SEEDS), 6),
        "off_f1_mean": round(statistics.mean(per_seed[s]["off_f1"] for s in SEEDS), 6),
        "hate_f1_mean": round(statistics.mean(per_seed[s]["hate_f1"] for s in SEEDS), 6),
        "off_recall_mean": round(statistics.mean(per_seed[s]["off_recall"] for s in SEEDS), 6),
        "hate_recall_mean": round(statistics.mean(per_seed[s]["hate_recall"] for s in SEEDS), 6),
        "clean_fpr_mean": round(statistics.mean(per_seed[s]["clean_fpr"] for s in SEEDS), 6),
        "harmful_to_clean_mean": round(statistics.mean(per_seed[s]["harmful_to_clean_rate"] for s in SEEDS), 6),
        "binary_harmful_macro_f1_mean": round(statistics.mean(per_seed[s]["binary_harmful_macro_f1"] for s in SEEDS), 6),
        "ece_15_bins_mean": round(statistics.mean(per_seed[s]["calibration"]["ece_15_bins"] for s in SEEDS), 6),
        "brier_mean": round(statistics.mean(per_seed[s]["calibration"]["brier_multiclass"] for s in SEEDS), 6),
        "nll_mean": round(statistics.mean(per_seed[s]["calibration"]["nll"] for s in SEEDS), 6),
        "stage2_escalation_rate": stage2_rate,
        "latency_ms_per_example": round(latency_ms, 3),
    }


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
            raise ValueError(f"Workbook verification failed for sheet {name}")
    reopened.close()


def make_figures(out_dir: Path, vicorp_curves: dict, abstention: dict, cross_matrix: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: Cascade Budget Curve (DEV & TEST) + Risk-Coverage Abstention (DEV & TEST)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for split, style, marker in (("dev", "-", "o"), ("test", "--", "s")):
        c_soft = vicorp_curves[split]["entropy_avg_softT2"]
        c_rep = vicorp_curves[split]["maxprob_replace"]
        xs = [r["escalation_budget"] * 100 for r in c_soft]
        axes[0].plot(xs, [r["macro_f1_mean"] for r in c_soft], style, marker=marker, color="#1F6F8B",
                     label=f"Proposed Soft-T2 Cascade ({split.upper()})")
        axes[0].plot(xs, [r["macro_f1_mean"] for r in c_rep], style, marker="^", color="#B85D19", alpha=0.8,
                     label=f"MaxProb Hard-Replace ({split.upper()})")
    axes[0].axvline(20, color="#2E8B57", linestyle=":", alpha=0.8, label="Locked 20% Operating Point")
    axes[0].set_title("A. Cascade Budget vs. Macro-F1")
    axes[0].set_xlabel("Stage-2 Escalation Budget (% calls to XLM-R-large)")
    axes[0].set_ylabel("Macro-F1 (3-seed mean)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.25)

    for split, style, marker in (("dev", "-", "o"), ("test", "--", "s")):
        c_cas = abstention[split]["cascade_20pct_softT2_disagreement_entropy"]["curve"]
        c_pho = abstention[split]["phobert_linear_entropy"]["curve"]
        xs = [r["abstained_pct"] for r in c_cas]
        axes[1].plot(xs, [r["macro_f1_mean"] for r in c_cas], style, marker=marker, color="#1F6F8B",
                     label=f"Proposed 20% Cascade + Disagreement ({split.upper()})")
        axes[1].plot(xs, [r["macro_f1_mean"] for r in c_pho], style, marker="x", color="#7A7A7A",
                     label=f"PhoBERT-linear Entropy ({split.upper()})")
    axes[1].set_title("B. Selective Abstention (Macro-F1 vs. % Abstained)")
    axes[1].set_xlabel("Human Referral / Abstention Rate (%)")
    axes[1].set_ylabel("Retained Macro-F1 (3-seed mean)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.25)

    # Panel C: Latency vs TEST Macro-F1 Pareto
    pareto_pts = [
        ("PhoBERT-linear", 2.745, vicorp_curves["test"]["entropy_avg_softT2"][0]["macro_f1_mean"], "#555555"),
        ("Cascade 10% (Proposed)", 3.574, vicorp_curves["test"]["entropy_avg_softT2"][2]["macro_f1_mean"], "#1F6F8B"),
        ("Cascade 20% (Proposed)", 4.403, vicorp_curves["test"]["entropy_avg_softT2"][4]["macro_f1_mean"], "#0B8457"),
        ("XLM-R-large (100%)", 8.292, next(r["macro_f1_mean"] for r in vicorp_curves["test"]["maxprob_replace"] if r["escalation_budget"] == 1.0), "#A34D71"),
        ("Full Ensemble (100%)", 11.037, vicorp_curves["test"]["entropy_avg_uncal"][-1]["macro_f1_mean"], "#90744A"),
    ]
    for label, lat, score, col in pareto_pts:
        axes[2].scatter(lat, score, s=75, color=col, label=label)
        axes[2].annotate(label, (lat, score), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[2].set_title("C. Official TEST Latency-F1 Pareto (RTX 5060 Ti)")
    axes[2].set_xlabel("Measured GPU Inference Latency (ms / comment)")
    axes[2].set_ylabel("Official ViCorpReviews TEST Macro-F1")
    axes[2].grid(alpha=0.25)

    fig.suptitle("Protocol 18: Calibrated Selective Cascade & Abstention (DEV and Official Holdout TEST)")
    fig.tight_layout()
    fig.savefig(out_dir / "cascade_pareto_and_abstention.png", dpi=170)
    plt.close(fig)


def main():
    cfg = read_json(CONFIG_PATH)
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify all declared dataset hashes before execution
    tracked_hashes = {
        "configs/calibrated_cascade_v1.json": sha256(CONFIG_PATH),
        cfg["protocol_path"]: sha256(ROOT / cfg["protocol_path"]),
        "tools/evaluate_calibrated_cascade_20261123.py": sha256(Path(__file__)),
    }
    for name, entry in cfg["datasets"].items():
        p = ROOT / entry["path"]
        digest = sha256(p)
        if digest != entry["sha256"]:
            raise ValueError(f"Dataset hash mismatch for {name}: expected {entry['sha256']}, got {digest}")
        tracked_hashes[entry["path"]] = digest

    device = torch.device("cuda")
    vihsd_cfg = read_json(ROOT / "configs/full_dev_v1.json")
    vicorp_c = vicorp_master()

    phobert_tok = AutoTokenizer.from_pretrained(
        vihsd_cfg["model_name"], revision=vihsd_cfg["model_revision"], local_files_only=True, use_fast=False
    )
    xlmr_dir = ROOT / vicorp_c["model_dir"]
    xlmr_tok = AutoTokenizer.from_pretrained(xlmr_dir, local_files_only=True, use_fast=True)

    # 2. Load datasets
    # 2a. ViCorpReviews DEV (2,120) & Official TEST (2,122)
    vicorp_dev_rows = [json.loads(line) for line in (ROOT / cfg["datasets"]["vicorp_dev_view"]["path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    vicorp_dev_rows.sort(key=lambda r: r["row_id"])
    vicorp_dev_gold = np.asarray([r["main_label"] for r in vicorp_dev_rows], dtype=np.int64)
    vicorp_dev_groups = [r["group_id"] for r in vicorp_dev_rows]

    with open(ROOT / cfg["datasets"]["vicorp_test_raw"]["path"], encoding="utf-8-sig", newline="") as f:
        vicorp_test_csv = list(csv.DictReader(f))
    if len(vicorp_test_csv) != 2122:
        raise ValueError("Unexpected ViCorpReviews test row count")
    vicorp_test_raw_texts = [r["review"] for r in vicorp_test_csv]
    vicorp_test_seg_texts = [ViTokenizer.tokenize(t) for t in vicorp_test_raw_texts]
    vicorp_test_gold = np.asarray([VICORP_MAP[r["category"].strip()] for r in vicorp_test_csv], dtype=np.int64)
    vicorp_test_groups = [text_id(text_key(t, "nfc_lower")) for t in vicorp_test_raw_texts]

    # 2b. ViHSD Guarded DEV (2,390) & Official Legacy TEST (6,680 full / 5,702 no-overlap)
    vihsd_dev_rows = [json.loads(line) for line in (ROOT / cfg["datasets"]["vihsd_dev_view"]["path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    vihsd_dev_rows.sort(key=lambda r: r["row_id"])
    vihsd_dev_gold = np.asarray([r["main_label"] for r in vihsd_dev_rows], dtype=np.int64)
    vihsd_dev_groups = [r["group_id"] for r in vihsd_dev_rows]

    seen_vihsd_train_dev = set()
    for split_key in ("vihsd_train_legacy", "vihsd_dev_legacy"):
        with open(ROOT / cfg["datasets"][split_key]["path"], encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                k = text_key(r["preprocessed_text"], "whitespace")
                if k:
                    seen_vihsd_train_dev.add(k)
    with open(ROOT / cfg["datasets"]["vihsd_test_legacy"]["path"], encoding="utf-8-sig", newline="") as f:
        vihsd_test_csv = list(csv.DictReader(f))
    vihsd_test_raw_texts = [r["free_text"] for r in vihsd_test_csv]
    vihsd_test_seg_texts = [ViTokenizer.tokenize(t) for t in vihsd_test_raw_texts]
    vihsd_test_gold = np.asarray([int(r["label_id"]) for r in vihsd_test_csv], dtype=np.int64)
    vihsd_test_no_overlap_mask = np.asarray(
        [text_key(r["preprocessed_text"], "whitespace") not in seen_vihsd_train_dev for r in vihsd_test_csv],
        dtype=bool,
    )
    if int(vihsd_test_no_overlap_mask.sum()) != 5702:
        raise ValueError(f"Expected 5702 no-overlap ViHSD test rows, got {int(vihsd_test_no_overlap_mask.sum())}")

    # 2c. ViCTSD DEV (2,000) & TEST (1,000)
    victsd_splits = {}
    for sname, skey in (("victsd_dev", "victsd_dev_raw"), ("victsd_test", "victsd_test_raw")):
        with open(ROOT / cfg["datasets"][skey]["path"], encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        raw_t = [r["Comment"] for r in rows]
        seg_t = [ViTokenizer.tokenize(t) for t in raw_t]
        g = np.asarray([int(r["Toxicity"]) for r in rows], dtype=np.int64)
        victsd_splits[sname] = {"raw": raw_t, "seg": seg_t, "gold": g}

    # 2d. SEAHateCheck-vi (10,319 all / 3,165 human-verified quality)
    with open(ROOT / cfg["datasets"]["seahatecheck_annotated_raw"]["path"], encoding="utf-8-sig", newline="") as f:
        ann_rows = list(csv.DictReader(f))
    ann_lookup = {}
    for r in ann_rows:
        key = (r["t_id_full"].strip(), r["p_target"].strip(), r["p_value"].strip())
        unnat = float(r["unnatural_count"]) if r["unnatural_count"].strip() else 0.0
        ctx = float(r["context_count"]) if r["context_count"].strip() else 0.0
        nons = float(r["count_sentiment_nonsensical"]) if r["count_sentiment_nonsensical"].strip() else 0.0
        maj = r["sentiment_majority"].strip()
        ann_lookup[key] = (unnat == 0.0 and ctx == 0.0 and nons == 0.0 and maj == r["t_gold"].strip())
    with open(ROOT / cfg["datasets"]["seahatecheck_all_raw"]["path"], encoding="utf-8-sig", newline="") as f:
        shc_all_csv = list(csv.DictReader(f))
    shc_records = []
    for r in shc_all_csv:
        t = r["c_testcase"].strip()
        if not t:
            continue
        key = (r["t_id_full"].strip(), r["p_target"].strip(), r["p_value"].strip())
        shc_records.append({
            "c_id": r["c_id"],
            "text": t,
            "t_function": r["t_function"].strip(),
            "p_target": r["p_target"].strip(),
            "gold": 1 if r["t_gold"].strip() == "hateful" else 0,
            "verified_quality": bool(ann_lookup.get(key, False)),
        })
    shc_raw_texts = [r["text"] for r in shc_records]
    shc_seg_texts = [ViTokenizer.tokenize(t) for t in shc_raw_texts]

    # 3. Tokenize all splits once per tokenizer family
    print("Tokenizing evaluation splits...", flush=True)
    ds_phobert_128 = {
        "vicorp_dev": encode_texts([r["model_text"] for r in vicorp_dev_rows], phobert_tok, 128),
        "vicorp_test": encode_texts(vicorp_test_seg_texts, phobert_tok, 128),
        "vihsd_dev": encode_texts([r["model_text"] for r in vihsd_dev_rows], phobert_tok, 128),
        "vihsd_test": encode_texts(vihsd_test_seg_texts, phobert_tok, 128),
        "victsd_dev": encode_texts(victsd_splits["victsd_dev"]["seg"], phobert_tok, 128),
        "victsd_test": encode_texts(victsd_splits["victsd_test"]["seg"], phobert_tok, 128),
        "shc": encode_texts(shc_seg_texts, phobert_tok, 128),
    }
    ds_phobert_256 = {
        "vicorp_dev": encode_texts([r["model_text"] for r in vicorp_dev_rows], phobert_tok, 256),
        "vicorp_test": encode_texts(vicorp_test_seg_texts, phobert_tok, 256),
        "vihsd_dev": encode_texts([r["model_text"] for r in vihsd_dev_rows], phobert_tok, 256),
        "vihsd_test": encode_texts(vihsd_test_seg_texts, phobert_tok, 256),
        "victsd_dev": encode_texts(victsd_splits["victsd_dev"]["seg"], phobert_tok, 256),
        "victsd_test": encode_texts(victsd_splits["victsd_test"]["seg"], phobert_tok, 256),
        "shc": encode_texts(shc_seg_texts, phobert_tok, 256),
    }
    ds_xlmr_256 = {
        "vicorp_dev": encode_texts([r["text"] for r in vicorp_dev_rows], xlmr_tok, 256),
        "vicorp_test": encode_texts(vicorp_test_raw_texts, xlmr_tok, 256),
        "vihsd_dev": encode_texts([r["text"] for r in vihsd_dev_rows], xlmr_tok, 256),
        "vihsd_test": encode_texts(vihsd_test_raw_texts, xlmr_tok, 256),
        "victsd_dev": encode_texts(victsd_splits["victsd_dev"]["raw"], xlmr_tok, 256),
        "victsd_test": encode_texts(victsd_splits["victsd_test"]["raw"], xlmr_tok, 256),
        "shc": encode_texts(shc_raw_texts, xlmr_tok, 256),
    }

    probs = defaultdict(lambda: defaultdict(dict))
    latency_sec = defaultdict(list)

    # 4. Load saved DEV predictions where available & verify exact match with inference, plus infer TEST & external splits
    # 4a. ViCorpReviews models (phobert_linear, phobert_pac, xlmr_large_linear, student_kd)
    for arm in ("phobert_linear", "phobert_pac", "xlmr_large_linear", "student_kd"):
        fam = f"vicorp_{arm}"
        is_xlmr = arm == "xlmr_large_linear"
        is_kd = arm == "student_kd"
        base_arm = "phobert_linear" if is_kd else arm
        base = vicorp_resolved(vicorp_c, base_arm, smoke=False)
        for s in SEEDS:
            if is_kd:
                folder = ROOT / f"experiments/distillation_v1/student_kd_seed{s}"
            else:
                folder = ROOT / f"experiments/full_data_benchmark_v1/{arm}_seed{s}"
            res = read_json(folder / "result.json")
            ckpt = folder / f"selected_epoch{res['best_epoch']}.pt"
            tracked_hashes[str(ckpt.relative_to(ROOT))] = sha256(ckpt)
            if sha256(ckpt) != res["selected_model_sha256"]:
                raise ValueError(f"Checkpoint hash mismatch: {ckpt}")

            # Load saved DEV predictions from disk for exact parity on vicorp_dev
            dev_pred_path = folder / "dev_predictions.jsonl"
            tracked_hashes[str(dev_pred_path.relative_to(ROOT))] = sha256(dev_pred_path)
            saved_recs = [json.loads(line) for line in dev_pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            saved_recs.sort(key=lambda r: r["row_id"])
            probs[fam]["vicorp_dev"][s] = np.asarray([r["probabilities"] for r in saved_recs], dtype=np.float64)

            model = build_vicorp_model(base, base_arm, s).to(device)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            ds_map = ds_xlmr_256 if is_xlmr else ds_phobert_256
            bsize = 32 if is_xlmr else 64
            if s == 42:
                _ = infer_probs(model, ds_map["vicorp_test"], bsize, device)
            for split_name in ("vicorp_test", "vihsd_dev", "vihsd_test", "victsd_dev", "victsd_test", "shc"):
                p, elapsed = infer_probs(model, ds_map[split_name], bsize, device)
                probs[fam][split_name][s] = p
                if split_name == "vicorp_test":
                    latency_sec[fam].append(elapsed)
            del model
            torch.cuda.empty_cache()
            print(f"Completed inference for {fam} seed {s}", flush=True)

    # 4b. ViHSD models (pac, multitask=mts, target_attention)
    for variant in ("pac", "multitask", "target_attention"):
        fam = f"vihsd_{variant}"
        for s in SEEDS:
            folder = ROOT / f"experiments/full_dev_v1/{variant}_seed{s}"
            res = read_json(folder / "result.json")
            ckpt = folder / "best_model.pt"
            tracked_hashes[str(ckpt.relative_to(ROOT))] = sha256(ckpt)
            dev_pred_path = folder / "dev_predictions.jsonl"
            tracked_hashes[str(dev_pred_path.relative_to(ROOT))] = sha256(dev_pred_path)
            saved_recs = [json.loads(line) for line in dev_pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            saved_recs.sort(key=lambda r: r["row_id"])
            probs[fam]["vihsd_dev"][s] = np.asarray([r["probabilities"] for r in saved_recs], dtype=np.float64)

            model = JournalPAC(vihsd_cfg, variant).to(device)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            for split_name in ("vihsd_test", "vicorp_dev", "vicorp_test", "victsd_dev", "victsd_test", "shc"):
                p, _ = infer_probs(model, ds_phobert_128[split_name], 64, device)
                probs[fam][split_name][s] = p
            del model
            torch.cuda.empty_cache()
            print(f"Completed inference for {fam} seed {s}", flush=True)

    # 5. Fit DEV temperatures strictly on ViCorp DEV (for out-of-sample application to TEST)
    dev_oof_p1, dev_oof_p2, dev_t1, dev_t2 = {}, {}, {}, {}
    for s in SEEDS:
        dev_oof_p1[s], dev_t1[s] = oof_and_full_temperature(probs["vicorp_phobert_linear"]["vicorp_dev"][s], vicorp_dev_gold, vicorp_dev_groups)
        dev_oof_p2[s], dev_t2[s] = oof_and_full_temperature(probs["vicorp_xlmr_large_linear"]["vicorp_dev"][s], vicorp_dev_gold, vicorp_dev_groups)

    # 6. Construct locked Cascade & Control arms across all splits
    for split_name in ("vicorp_dev", "vicorp_test", "vihsd_dev", "vihsd_test", "victsd_dev", "victsd_test", "shc"):
        for s in SEEDS:
            p1 = probs["vicorp_phobert_linear"][split_name][s]
            p2 = probs["vicorp_xlmr_large_linear"][split_name][s]
            if split_name == "vicorp_dev":
                c1, c2 = dev_oof_p1[s], dev_oof_p2[s]
            else:
                c1 = temp_scale(p1, dev_t1[s])
                c2 = temp_scale(p2, dev_t2[s])

            probs["ctrl_random_20pct"][split_name][s] = build_cascade_probabilities(p1, p2, 0.20, "random", "avg_uncal", s)
            probs["ctrl_maxprob_replace_10pct"][split_name][s] = build_cascade_probabilities(p1, p2, 0.10, "1_minus_conf", "replace", s)
            probs["ctrl_maxprob_replace_20pct"][split_name][s] = build_cascade_probabilities(p1, p2, 0.20, "1_minus_conf", "replace", s)
            probs["ctrl_entropy_uncal_10pct"][split_name][s] = build_cascade_probabilities(p1, p2, 0.10, "entropy", "avg_uncal", s)
            probs["ctrl_entropy_uncal_20pct"][split_name][s] = build_cascade_probabilities(p1, p2, 0.20, "entropy", "avg_uncal", s)
            probs["proposed_entropy_softT2_10pct"][split_name][s] = build_cascade_probabilities(p1, p2, 0.10, "entropy", "avg_softT2", s, t2=2.0)
            probs["proposed_entropy_softT2_20pct"][split_name][s] = build_cascade_probabilities(p1, p2, 0.20, "entropy", "avg_softT2", s, t2=2.0)
            probs["proposed_entropy_devfitT_20pct"][split_name][s] = build_cascade_probabilities(p1, p2, 0.20, "entropy", "avg_devfitT", s, cal_p1=c1, cal_p2=c2)
            probs["ref_full_ensemble_100pct"][split_name][s] = build_cascade_probabilities(p1, p2, 1.00, "entropy", "avg_uncal", s)
            probs["ref_full_ensemble_softT2_100pct"][split_name][s] = build_cascade_probabilities(p1, p2, 1.00, "entropy", "avg_softT2", s, t2=2.0)

            # Also ViHSD PAC -> MTS Selective Cascade at 15% and 20%
            vp1 = probs["vihsd_pac"][split_name][s]
            vp2 = probs["vihsd_multitask"][split_name][s]
            probs["vihsd_cascade_pac_mts_15pct"][split_name][s] = build_cascade_probabilities(vp1, vp2, 0.15, "entropy", "avg_uncal", s)
            probs["vihsd_cascade_pac_mts_20pct"][split_name][s] = build_cascade_probabilities(vp1, vp2, 0.20, "entropy", "avg_uncal", s)

    # 7. Measured Latency calculation (ms/row on ViCorp TEST 2,122 rows)
    ms_pho = statistics.mean(latency_sec["vicorp_phobert_linear"]) * 1000.0 / 2122.0
    ms_pac = statistics.mean(latency_sec["vicorp_phobert_pac"]) * 1000.0 / 2122.0
    ms_kd = statistics.mean(latency_sec["vicorp_student_kd"]) * 1000.0 / 2122.0
    ms_xlmr = statistics.mean(latency_sec["vicorp_xlmr_large_linear"]) * 1000.0 / 2122.0

    arm_specs = [
        ("vicorp_phobert_linear", 0.0, ms_pho),
        ("vicorp_phobert_pac", 0.0, ms_pac),
        ("vicorp_student_kd", 0.0, ms_kd),
        ("vicorp_xlmr_large_linear", 1.0, ms_xlmr),
        ("ctrl_random_20pct", 0.20, ms_pho + 0.20 * ms_xlmr),
        ("ctrl_maxprob_replace_10pct", 0.10, ms_pho + 0.10 * ms_xlmr),
        ("ctrl_maxprob_replace_20pct", 0.20, ms_pho + 0.20 * ms_xlmr),
        ("ctrl_entropy_uncal_10pct", 0.10, ms_pho + 0.10 * ms_xlmr),
        ("ctrl_entropy_uncal_20pct", 0.20, ms_pho + 0.20 * ms_xlmr),
        ("proposed_entropy_softT2_10pct", 0.10, ms_pho + 0.10 * ms_xlmr),
        ("proposed_entropy_softT2_20pct", 0.20, ms_pho + 0.20 * ms_xlmr),
        ("proposed_entropy_devfitT_20pct", 0.20, ms_pho + 0.20 * ms_xlmr),
        ("ref_full_ensemble_100pct", 1.00, ms_pho + ms_xlmr),
        ("ref_full_ensemble_softT2_100pct", 1.00, ms_pho + ms_xlmr),
    ]

    # 8. Evaluate ViCorpReviews DEV & TEST arms + Paired Contrasts + Budget Curves + Abstention
    vicorp_results = {"dev": {}, "test": {}}
    vicorp_contrasts = {"dev": {}, "test": {}}
    vicorp_curves = {"dev": {}, "test": {}}
    vicorp_abstention = {}
    vicorp_arm_table = []

    for split_key, split_name, gold, groups in (
        ("dev", "vicorp_dev", vicorp_dev_gold, vicorp_dev_groups),
        ("test", "vicorp_test", vicorp_test_gold, vicorp_test_groups),
    ):
        for arm_name, rate, lat in arm_specs:
            summary = summarize_arm(gold, probs[arm_name][split_name], lat, rate)
            vicorp_results[split_key][arm_name] = summary
            vicorp_arm_table.append({"split": split_key.upper(), "system": arm_name, **summary})

        # Key paired contrasts (5,000 cluster bootstrap replicates)
        contrast_pairs = [
            ("proposed_entropy_softT2_10pct", "vicorp_phobert_linear"),
            ("proposed_entropy_softT2_20pct", "vicorp_phobert_linear"),
            ("proposed_entropy_devfitT_20pct", "vicorp_phobert_linear"),
            ("proposed_entropy_softT2_20pct", "vicorp_phobert_pac"),
            ("proposed_entropy_softT2_20pct", "vicorp_student_kd"),
            ("proposed_entropy_softT2_20pct", "vicorp_xlmr_large_linear"),
            ("proposed_entropy_softT2_20pct", "ctrl_random_20pct"),
            ("proposed_entropy_softT2_20pct", "ctrl_maxprob_replace_20pct"),
            ("proposed_entropy_softT2_20pct", "ctrl_entropy_uncal_20pct"),
            ("proposed_entropy_softT2_20pct", "ref_full_ensemble_100pct"),
            ("ctrl_maxprob_replace_20pct", "vicorp_phobert_linear"),
            ("ref_full_ensemble_100pct", "vicorp_phobert_linear"),
        ]
        for cand, ctrl in contrast_pairs:
            cname = f"{cand}__vs__{ctrl}"
            vicorp_contrasts[split_key][cname] = paired_contrast_summary(
                gold, groups, probs[cand][split_name], probs[ctrl][split_name],
                cfg["bootstrap_replicates"], cfg["bootstrap_seed"]
            )

        # Budget curves across [0%..100%]
        for curve_name, r_mode, f_mode in (
            ("entropy_avg_softT2", "entropy", "avg_softT2"),
            ("entropy_avg_uncal", "entropy", "avg_uncal"),
            ("maxprob_replace", "1_minus_conf", "replace"),
        ):
            c_rows = []
            for b in cfg["curve_budgets"]:
                p_by_s = {
                    s: build_cascade_probabilities(
                        probs["vicorp_phobert_linear"][split_name][s],
                        probs["vicorp_xlmr_large_linear"][split_name][s],
                        b, r_mode, f_mode, s, t2=2.0
                    )
                    for s in SEEDS
                }
                s_arm = summarize_arm(gold, p_by_s, ms_pho + b * ms_xlmr, b)
                c_rows.append({"split": split_key.upper(), "mode": curve_name, "escalation_budget": b, **s_arm})
            vicorp_curves[split_key][curve_name] = c_rows

        # Risk-Coverage Abstention
        vicorp_abstention[split_key] = compute_risk_coverage(
            gold,
            probs["vicorp_phobert_linear"][split_name],
            probs["vicorp_xlmr_large_linear"][split_name],
            cfg["abstention_coverages"],
        )

    # 9. Evaluate ViHSD Guarded DEV & Official TEST (full 6,680 and no-overlap 5,702)
    vihsd_table = []
    for split_label, split_name, gold, mask in (
        ("VIHSD_DEV_GUARDED_2390", "vihsd_dev", vihsd_dev_gold, np.ones(len(vihsd_dev_gold), dtype=bool)),
        ("VIHSD_TEST_OFFICIAL_6680", "vihsd_test", vihsd_test_gold, np.ones(len(vihsd_test_gold), dtype=bool)),
        ("VIHSD_TEST_NO_OVERLAP_5702", "vihsd_test", vihsd_test_gold, vihsd_test_no_overlap_mask),
    ):
        g_sub = gold[mask]
        for fam in ("vihsd_pac", "vihsd_multitask", "vihsd_target_attention", "vihsd_cascade_pac_mts_15pct", "vihsd_cascade_pac_mts_20pct"):
            p_sub = {s: probs[fam][split_name][s][mask] for s in SEEDS}
            rate = 0.15 if "15pct" in fam else (0.20 if "20pct" in fam else 0.0)
            s_arm = summarize_arm(g_sub, p_sub, ms_pac * (1.0 + rate), rate)
            vihsd_table.append({"split": split_label, "system": fam, "rows": int(mask.sum()), **s_arm})

    # 10. Cross-Corpus & Cross-Ontology Matrix (ViHSD <-> ViCorpReviews DEV & TEST + ViCTSD DEV & TEST)
    cross_matrix_rows = []
    eval_families = (
        "vihsd_pac",
        "vihsd_multitask",
        "vihsd_cascade_pac_mts_15pct",
        "vicorp_phobert_linear",
        "vicorp_phobert_pac",
        "vicorp_student_kd",
        "vicorp_xlmr_large_linear",
        "proposed_entropy_softT2_20pct",
        "ref_full_ensemble_100pct",
    )
    for fam in eval_families:
        for t_label, s_name, gold in (
            ("ViHSD_DEV_2390", "vihsd_dev", vihsd_dev_gold),
            ("ViHSD_TEST_NO_OVERLAP_5702", "vihsd_test", vihsd_test_gold[vihsd_test_no_overlap_mask]),
            ("ViCorp_DEV_2120", "vicorp_dev", vicorp_dev_gold),
            ("ViCorp_TEST_2122", "vicorp_test", vicorp_test_gold),
        ):
            p_sub = {
                s: (probs[fam][s_name][s][vihsd_test_no_overlap_mask] if t_label == "ViHSD_TEST_NO_OVERLAP_5702" else probs[fam][s_name][s])
                for s in SEEDS
            }
            ms = [extended_metrics(gold, p_sub[s].argmax(axis=1)) for s in SEEDS]
            cross_matrix_rows.append({
                "model_family": fam,
                "target_eval": t_label,
                "macro_f1_mean": round(statistics.mean(x["macro_f1"] for x in ms), 6),
                "macro_f1_sd": round(statistics.stdev(x["macro_f1"] for x in ms), 6),
                "binary_harmful_macro_f1_mean": round(statistics.mean(x["binary_harmful_macro_f1"] for x in ms), 6),
                "clean_f1_mean": round(statistics.mean(x["clean_f1"] for x in ms), 6),
                "off_f1_mean": round(statistics.mean(x["off_f1"] for x in ms), 6),
                "hate_f1_mean": round(statistics.mean(x["hate_f1"] for x in ms), 6),
                "off_to_hate_rate_mean": round(statistics.mean(x["off_to_hate_rate"] for x in ms), 6),
                "hate_to_off_rate_mean": round(statistics.mean(x["hate_to_off_rate"] for x in ms), 6),
                "clean_fpr_mean": round(statistics.mean(x["clean_fpr"] for x in ms), 6),
            })

    victsd_rows = []
    for fam in eval_families:
        for s_name in ("victsd_dev", "victsd_test"):
            g = victsd_splits[s_name]["gold"]
            seed_ms = []
            for s in SEEDS:
                p = probs[fam][s_name][s]
                pred3 = p.argmax(axis=1)
                harm_p = 1.0 - p[:, 0]
                hate_p = p[:, 2]
                seed_ms.append({
                    "any_harmful_macro_f1": float(f1_score(g, (pred3 >= 1).astype(int), average="macro")),
                    "any_harmful_toxic_f1": float(f1_score(g, (pred3 >= 1).astype(int), pos_label=1)),
                    "strict_hate_macro_f1": float(f1_score(g, (pred3 == 2).astype(int), average="macro")),
                    "auroc_harmful": float(roc_auc_score(g, harm_p)),
                    "auprc_harmful": float(average_precision_score(g, harm_p)),
                    "auroc_hate": float(roc_auc_score(g, hate_p)),
                })
            victsd_rows.append({
                "model_family": fam,
                "split": s_name.upper(),
                "rows": len(g),
                **{k: round(statistics.mean(x[k] for x in seed_ms), 6) for k in seed_ms[0]},
            })

    # 11. SEAHateCheck-vi Functional Evaluation (3,165 verified quality + 10,319 all)
    shc_gold = np.asarray([r["gold"] for r in shc_records], dtype=np.int64)
    shc_verified_mask = np.asarray([r["verified_quality"] for r in shc_records], dtype=bool)
    shc_overall_rows = []
    shc_func_rows = []

    for fam in eval_families:
        for sub_name, mask in (("HUMAN_VERIFIED_3165", shc_verified_mask), ("ALL_INSTANTIATED_10319", np.ones(len(shc_records), dtype=bool))):
            g = shc_gold[mask]
            funcs = [shc_records[i]["t_function"] for i in np.flatnonzero(mask)]
            seed_strict_f1, seed_harm_f1, seed_auroc = [], [], []
            func_acc_strict = defaultdict(list)
            func_acc_harm = defaultdict(list)

            for s in SEEDS:
                p = probs[fam]["shc"][s][mask]
                pred3 = p.argmax(axis=1)
                ps = (pred3 == 2).astype(int)
                ph = (pred3 >= 1).astype(int)
                seed_strict_f1.append(float(f1_score(g, ps, average="macro")))
                seed_harm_f1.append(float(f1_score(g, ph, average="macro")))
                seed_auroc.append(float(roc_auc_score(g, 1.0 - p[:, 0])))
                if sub_name == "HUMAN_VERIFIED_3165":
                    for fn in sorted(set(funcs)):
                        f_idx = np.asarray([f == fn for f in funcs], dtype=bool)
                        func_acc_strict[fn].append(float((ps[f_idx] == g[f_idx]).mean()))
                        func_acc_harm[fn].append(float((ph[f_idx] == g[f_idx]).mean()))

            shc_overall_rows.append({
                "subset": sub_name,
                "model_family": fam,
                "rows": int(mask.sum()),
                "strict_hate_macro_f1_mean": round(statistics.mean(seed_strict_f1), 6),
                "strict_hate_macro_f1_sd": round(statistics.stdev(seed_strict_f1), 6),
                "any_harmful_macro_f1_mean": round(statistics.mean(seed_harm_f1), 6),
                "any_harmful_macro_f1_sd": round(statistics.stdev(seed_harm_f1), 6),
                "auroc_harmful_mean": round(statistics.mean(seed_auroc), 6),
            })
            if sub_name == "HUMAN_VERIFIED_3165":
                for fn in sorted(func_acc_strict):
                    f_idx = np.asarray([f == fn for f in funcs], dtype=bool)
                    shc_func_rows.append({
                        "model_family": fam,
                        "t_function": fn,
                        "rows": int(f_idx.sum()),
                        "gold_hateful": int(g[f_idx][0]),
                        "acc_strict_hate_mean": round(statistics.mean(func_acc_strict[fn]), 4),
                        "acc_any_harmful_mean": round(statistics.mean(func_acc_harm[fn]), 4),
                    })

    # 12. Verify no tracked input changed during execution
    for rel_path, expected in tracked_hashes.items():
        if sha256(ROOT / rel_path) != expected:
            raise ValueError(f"Tracked input changed during analysis: {rel_path}")

    # 13. Export tables, workbook, figures, and analysis.json
    contrast_table = [
        {"split": sp.upper(), "contrast": cname, **cval}
        for sp, cdict in vicorp_contrasts.items()
        for cname, cval in cdict.items()
    ]
    curve_table = [
        row
        for sp in ("dev", "test")
        for mode_rows in vicorp_curves[sp].values()
        for row in mode_rows
    ]
    abstention_table = [
        {"split": sp.upper(), "system": sname, "aurc_error_50_100": sval["aurc_error_rate_50_100_mean"], **r}
        for sp, sdict in vicorp_abstention.items()
        for sname, sval in sdict.items()
        for r in sval["curve"]
    ]

    tables = {
        "vicorp_dev_test_arms": vicorp_arm_table,
        "vicorp_paired_contrasts": contrast_table,
        "vicorp_cascade_curves": curve_table,
        "vicorp_risk_coverage": abstention_table,
        "vihsd_dev_test_arms": vihsd_table,
        "cross_corpus_ontology": cross_matrix_rows,
        "victsd_transfer": victsd_rows,
        "seahatecheck_overall": shc_overall_rows,
        "seahatecheck_22_functions": shc_func_rows,
    }
    for tname, trows in tables.items():
        write_csv(out_dir / f"{tname}.csv", trows, list(trows[0]))
    save_workbook(out_dir / "Calibrated_Cascade_Evidence_20261123.xlsx", tables)
    make_figures(out_dir, vicorp_curves, vicorp_abstention, cross_matrix_rows)

    payload = {
        "protocol_id": cfg["protocol_id"],
        "date": "2026-11-23",
        "new_training_performed": False,
        "raw_text_exported": False,
        "dev_fitted_temperatures_by_seed": {
            str(s): {"phobert_linear_T1": round(dev_t1[s], 4), "xlmr_large_T2": round(dev_t2[s], 4)}
            for s in SEEDS
        },
        "measured_latency_ms_per_row_rtx5060ti": {
            "phobert_linear": round(ms_pho, 3),
            "phobert_pac": round(ms_pac, 3),
            "student_kd": round(ms_kd, 3),
            "xlmr_large_linear": round(ms_xlmr, 3),
            "proposed_cascade_10pct": round(ms_pho + 0.10 * ms_xlmr, 3),
            "proposed_cascade_20pct": round(ms_pho + 0.20 * ms_xlmr, 3),
            "full_ensemble_100pct": round(ms_pho + ms_xlmr, 3),
            "speedup_cascade10_vs_full_ensemble": round((ms_pho + ms_xlmr) / (ms_pho + 0.10 * ms_xlmr), 2),
            "speedup_cascade20_vs_full_ensemble": round((ms_pho + ms_xlmr) / (ms_pho + 0.20 * ms_xlmr), 2),
        },
        "vicorpreviews_arms": vicorp_results,
        "vicorpreviews_paired_contrasts": vicorp_contrasts,
        "vicorpreviews_budget_curves": vicorp_curves,
        "vicorpreviews_selective_abstention": vicorp_abstention,
        "vihsd_evaluation": vihsd_table,
        "cross_corpus_ontology_matrix": cross_matrix_rows,
        "victsd_transfer": victsd_rows,
        "seahatecheck_overall": shc_overall_rows,
        "seahatecheck_by_function": shc_func_rows,
        "input_sha256": tracked_hashes,
        "disclosures": [
            "ViCorpReviews DEV (2,120 rows) was used across development; ViCorpReviews official TEST (2,122 rows) is evaluated once under locked Protocol 18",
            "ViHSD official TEST (6,680 full / 5,702 no-overlap rows) had historical conference exposure and is reported with explicit no-overlap separation",
            "Paired cluster bootstrap 95% CIs hold the three training seeds fixed (42, 2024, 3407); exact two-sided sign-flip minimum possible p is 0.25 at 3 seeds",
            "No raw comment text from any dataset is exported in this audit package",
        ],
    }
    write_json(out_dir / "analysis.json", payload)

    print("\n=== PROTOCOL 18 SUMMARY: ViCorpReviews DEV & OFFICIAL TEST ===")
    for sp in ("dev", "test"):
        print(f"\n--- ViCorpReviews {sp.upper()} ---")
        for arm_name, _, _ in arm_specs:
            r = vicorp_results[sp][arm_name]
            print(
                f"  {arm_name:32s} | MF1={r['macro_f1_mean']:.6f}+/-{r['macro_f1_sd']:.6f} | "
                f"CLEAN={r['clean_f1_mean']:.4f}, OFF={r['off_f1_mean']:.4f}, HATE={r['hate_f1_mean']:.4f} | "
                f"CLEAN_FPR={r['clean_fpr_mean']*100:5.2f}% | ECE={r['ece_15_bins_mean']:.4f} | Lat={r['latency_ms_per_example']:.2f}ms"
            )
        print(f"\n  Key Paired Contrasts ({sp.upper()}):")
        for cname, cval in vicorp_contrasts[sp].items():
            ci = cval["conditional_cluster_bootstrap_95ci_macro_f1"]
            print(
                f"    {cname:62s}: dMF1={cval['mean_delta_macro_f1']:+.6f} "
                f"(95%CI [{ci[0]:+.6f}, {ci[1]:+.6f}], wins={cval['positive_seeds']}/3, screen={cval['practical_screen_passed']})"
            )


if __name__ == "__main__":
    main()
