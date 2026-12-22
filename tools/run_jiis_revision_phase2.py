"""Phase 2 (ZERO training, ZERO TEST labels touched) JIIS revision experiments:
1. Export frozen-checkpoint cross-domain DEV probabilities for the 10 PAC runs (verifying exact CM parity).
2. CT-02 (G02): 5-fold group OOF temperature scaling & routing on Work DEV (5 seeds), computing concatenated OOF ECE-15, Brier, NLL, Macro-F1 + 5,000 paired cluster bootstrap CIs.
3. CT-04 (G07): Prior-standardization + Oracle prior (naive vs CB-DRW-corrected) + 5-fold OOF BBSE (Lipton et al., 2018) + 5-fold OOF Saerens EM (Saerens et al., 2002) across 5 seeds.
4. CT-06 (G09): Stratified 100+100 unique-group error sample + Codebook + 2 blind Excel workbooks for independent coding.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src import full_data_benchmark as p16, review_extension as ext
from src.matched_transfer import PAC, load_inputs as load_matched_inputs, master_config as matched_cfg, resolved, run_folder as matched_run_folder, selected, workplace
from src.train import autocast
from tools.audit_common import read_json, sha256, write_csv, write_json
from tools.evaluate_calibration_controlled_cascade_v3_20261123 import (
    apply_controlled_online_cascade, extended_metrics, fit_temperature_nll, shannon_entropy, temp_scale,
)

OUT_DIR = ROOT / "audits" / "jiis_revision_20261218"
CROSS_DIR = OUT_DIR / "dev_cross_probs"
KIT_DIR = OUT_DIR / "error_coding_kit_private"
SEEDS = [42, 2024, 3407, 1234, 5678]
LABELS = ["CLEAN", "OFFENSIVE", "HATE"]
FOLD_SEED = 20261218


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_group_folds(group_ids: list[str], labels: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Deterministic stratified group K-fold assignment."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=FOLD_SEED)
    fold_ids = np.full(len(labels), -1, dtype=int)
    for k, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups=group_ids)):
        fold_ids[val_idx] = k
    assert (fold_ids >= 0).all()
    # Verify zero group leakage across folds
    seen = defaultdict(set)
    for g, k in zip(group_ids, fold_ids):
        seen[g].add(int(k))
    assert all(len(v) == 1 for v in seen.values()), "Group crossed fold boundary!"
    return fold_ids


def export_cross_domain_dev_probs() -> dict:
    """Forward-only DEV inference of the 10 frozen PAC checkpoints on the opposite DEV set. ZERO training, ZERO TEST."""
    print("=== Step 2.1: Checking / exporting frozen cross-domain DEV probabilities (NO training, NO TEST) ===", flush=True)
    CROSS_DIR.mkdir(parents=True, exist_ok=True)
    saved_analysis = read_json(ROOT / "audits/matched_pac_v1/dev_analysis.json")
    c = matched_cfg()
    cfg = resolved(c, PAC)

    # Check if all 10 cross-domain files already exist
    expected_files = [CROSS_DIR / f"{src}_to_{dst}_seed{s}.jsonl"
                      for src, dst in (("social", "work"), ("work", "social")) for s in SEEDS]
    if all(p.exists() for p in expected_files):
        print("  All 10 cross-domain DEV probability files already cached; verifying exact CM parity...", flush=True)
    else:
        social_views, social_ds = load_matched_inputs(c, PAC)
        work_views, work_ds = ext.load_inputs(ext.master_config(), PAC)
        dev_ds = {"social": social_ds["dev"], "work": work_ds["dev"]}
        dev_rows = {"social": social_views["dev"], "work": work_views["dev"]}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Running forward-only DEV inference on {device} for 10 frozen PAC checkpoints...", flush=True)
        for s in SEEDS:
            for src, dst, folder in (
                ("social", "work", matched_run_folder(c, PAC, s)),
                ("work", "social", workplace(s)),
            ):
                out_path = CROSS_DIR / f"{src}_to_{dst}_seed{s}.jsonl"
                if out_path.exists():
                    continue
                p16.configure_runtime(s)
                model = p16.build_model(cfg, PAC, s)
                model.load_state_dict(torch.load(selected(folder), map_location="cpu", weights_only=True))
                model.to(device).eval()
                loader = torch.utils.data.DataLoader(dev_ds[dst], batch_size=cfg["eval_batch_size"], shuffle=False)
                all_probs = []
                with torch.no_grad():
                    for cpu in loader:
                        batch = {k: v.to(device) for k, v in cpu.items()}
                        with autocast(cfg, device):
                            logits = model(batch["input_ids"], batch["attention_mask"])["main"]
                        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                        all_probs.append(probs)
                probs_arr = np.concatenate(all_probs, axis=0)
                rows_meta = dev_rows[dst]
                assert len(probs_arr) == len(rows_meta)
                with out_path.open("w", encoding="utf-8") as f:
                    for meta, pr in zip(rows_meta, probs_arr):
                        pred = int(np.argmax(pr))
                        f.write(json.dumps({
                            "row_id": meta["row_id"],
                            "group_id": meta["group_id"],
                            "gold": int(meta["main_label"]),
                            "prediction": pred,
                            "probabilities": [float(x) for x in pr],
                        }) + "\n")
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"    Exported {out_path.name}", flush=True)

    # Verify exact confusion-matrix parity against audits/matched_pac_v1/dev_analysis.json
    for src, dst in (("social", "work"), ("work", "social")):
        cell_key = f"{src}_to_{dst}"
        for s in SEEDS:
            rows = load_jsonl(CROSS_DIR / f"{cell_key}_seed{s}.jsonl")
            cm = np.zeros((3, 3), dtype=int)
            for r in rows:
                cm[r["gold"], r["prediction"]] += 1
            ref_cm = np.array(saved_analysis["cells"][cell_key]["matrices"][str(s)], dtype=int)
            assert np.array_equal(cm, ref_cm), f"CM parity mismatch on {cell_key} seed {s}: {cm.tolist()} vs {ref_cm.tolist()}"
    print("  [OK] Exact 3x3 CM parity verified across all 10 cross-domain DEV files!", flush=True)
    return {"verified": True, "files": [p.name for p in expected_files]}


def load_work_all_models() -> tuple[list[dict], dict[int, dict[str, np.ndarray]]]:
    """Load Work DEV cohort (sorted by row_id) and all 4 Work models across 5 seeds."""
    old_c, ext_c = p16.master_config(), ext.master_config()
    bundle = read_json(ROOT / ext_c["data_dir"] / "phobert/bundle.json")
    cohort = sorted(bundle["splits"]["dev"]["rows"], key=lambda r: r["row_id"])
    preds: dict[int, dict[str, np.ndarray]] = {}
    for s in SEEDS:
        preds[s] = {}
        for arm in ext.ARMS:
            folder = ext.run_folder(ext_c, arm, s) if (arm, s) in ext.PLAN else p16.run_folder(old_c, arm, s)
            rows = sorted(load_jsonl(folder / "dev_predictions.jsonl"), key=lambda r: r["row_id"])
            assert [r["row_id"] for r in rows] == [r["row_id"] for r in cohort]
            preds[s][arm] = np.asarray([r["probabilities"] for r in rows], dtype=np.float64)
    return cohort, preds


def run_ct02_oof_calibration() -> dict:
    """CT-02 (G02): 5-fold group OOF temperature scaling & routing on Work DEV (5 seeds).
    Computes concatenated OOF ECE-15, Brier, NLL, Macro-F1 per seed + 5,000 paired cluster bootstrap CIs.
    """
    print("=== Step 2.2: Running CT-02 (5-fold Group OOF Calibration & Routing on Work DEV) ===", flush=True)
    cohort, preds = load_work_all_models()
    gold = np.array([r["main_label"] for r in cohort], dtype=int)
    gids = [r["group_id"] for r in cohort]
    folds = build_group_folds(gids, gold, n_splits=5)

    # Save fold support for Work DEV
    work_fold_rows = []
    for k in range(5):
        m = folds == k
        cnt = np.bincount(gold[m], minlength=3)
        work_fold_rows.append({"domain": "Work_DEV", "fold": k, "total": int(m.sum()), "unique_groups": len(set(g for g, flag in zip(gids, m) if flag)), "CLEAN": int(cnt[0]), "OFFENSIVE": int(cnt[1]), "HATE": int(cnt[2])})

    LINEAR, PAC_ARM, LARGE = p16.ARMS
    VISO = "visobert_linear"
    systems = [LINEAR, PAC_ARM, VISO, LARGE, "linear_20_replace", "linear_20_soft", "pac_20_soft", "full_fusion"]

    oof_probs_by_seed: dict[int, dict[str, np.ndarray]] = {s: {} for s in SEEDS}
    fold_temps: dict[int, dict[str, list[float]]] = {s: defaultdict(list) for s in SEEDS}
    fold_taus: dict[int, dict[str, list[float]]] = {s: defaultdict(list) for s in SEEDS}
    oof_masks_by_seed: dict[int, dict[str, np.ndarray]] = {s: {} for s in SEEDS}
    scores_by_seed: dict[int, dict[str, dict]] = {s: {} for s in SEEDS}

    for s in SEEDS:
        n = len(gold)
        out_arrs = {sys_name: np.zeros((n, 3), dtype=np.float64) for sys_name in systems}
        lin_mask = np.zeros(n, dtype=bool)
        pac_mask = np.zeros(n, dtype=bool)
        for k in range(5):
            tr = folds != k
            va = folds == k
            # Fit scalar T ONLY on 4 training folds
            T = {arm: fit_temperature_nll(preds[s][arm][tr], gold[tr]) for arm in ext.ARMS}
            for arm, tv in T.items():
                fold_temps[s][arm].append(float(tv))
            # Apply frozen T to held-out fold k
            for arm in ext.ARMS:
                out_arrs[arm][va] = temp_scale(preds[s][arm][va], T[arm])
            # Fit entropy threshold tau_20 ONLY on 4 training folds (uncalibrated Stage-1 entropy)
            ent_lin_tr = shannon_entropy(preds[s][LINEAR][tr])
            tau_lin = float(np.quantile(ent_lin_tr, 0.80))
            fold_taus[s]["linear_20"].append(tau_lin)
            ent_pac_tr = shannon_entropy(preds[s][PAC_ARM][tr])
            tau_pac = float(np.quantile(ent_pac_tr, 0.80))
            fold_taus[s]["pac_20"].append(tau_pac)

            out_rep, m_rep = apply_controlled_online_cascade(preds[s][LINEAR][va], preds[s][LARGE][va], "entropy", tau_lin, "replace_allcal", T[LINEAR], T[LARGE])
            out_sft, m_sft = apply_controlled_online_cascade(preds[s][LINEAR][va], preds[s][LARGE][va], "entropy", tau_lin, "soft_allcal", T[LINEAR], T[LARGE])
            assert np.array_equal(m_rep, m_sft), "Hard and Soft routing masks must be identical!"
            out_pac, m_pac = apply_controlled_online_cascade(preds[s][PAC_ARM][va], preds[s][LARGE][va], "entropy", tau_pac, "soft_allcal", T[PAC_ARM], T[LARGE])

            out_arrs["linear_20_replace"][va] = out_rep
            out_arrs["linear_20_soft"][va] = out_sft
            out_arrs["pac_20_soft"][va] = out_pac
            out_arrs["full_fusion"][va] = 0.5 * (out_arrs[LINEAR][va] + out_arrs[LARGE][va])
            lin_mask[va] = m_sft
            pac_mask[va] = m_pac

        # Compute metrics on FULL CONCATENATED OOF array (N = 2,120) per seed — NO per-fold ECE averaging!
        oof_probs_by_seed[s] = out_arrs
        oof_masks_by_seed[s] = {"linear_20": lin_mask, "pac_20": pac_mask}
        for sys_name in systems:
            p = out_arrs[sys_name]
            assert np.allclose(p.sum(1), 1.0, atol=1e-6)
            m = extended_metrics(gold, p)
            if sys_name in ("linear_20_replace", "linear_20_soft"):
                m["realized_call_rate"] = float(lin_mask.mean())
            elif sys_name == "pac_20_soft":
                m["realized_call_rate"] = float(pac_mask.mean())
            elif sys_name in (LARGE, "full_fusion"):
                m["realized_call_rate"] = 1.0
            else:
                m["realized_call_rate"] = 0.0
            scores_by_seed[s][sys_name] = m

    # Summarize across 5 seeds and compare with in-sample DEV analysis
    insample = read_json(ROOT / "audits/review_dev_5seeds_20261214/analysis.json")["summary"]
    insample_map = {
        LINEAR: LINEAR, PAC_ARM: PAC_ARM, VISO: VISO, LARGE: LARGE,
        "linear_20_replace": f"{LINEAR}_20_replace",
        "linear_20_soft": f"{LINEAR}_20_soft",
        "pac_20_soft": f"{PAC_ARM}_20_soft",
        "full_fusion": "full_fusion",
    }
    summary = {}
    csv_rows = []
    for sys_name in systems:
        vals = [scores_by_seed[s][sys_name] for s in SEEDS]
        agg = {}
        for metric in ("macro_f1", "off_f1", "ece_15_bins", "brier", "nll", "realized_call_rate"):
            arr = [v[metric] for v in vals]
            agg[metric] = {"mean": float(statistics.mean(arr)), "sd": float(statistics.stdev(arr))}
        summary[sys_name] = agg
        ref = insample[insample_map[sys_name]]
        csv_rows.append({
            "system": sys_name,
            "oof_call_pct": round(100.0 * agg["realized_call_rate"]["mean"], 2),
            "oof_macro_f1_mean": round(agg["macro_f1"]["mean"], 4),
            "oof_macro_f1_sd": round(agg["macro_f1"]["sd"], 4),
            "oof_off_f1_mean": round(agg["off_f1"]["mean"], 4),
            "oof_ece15_mean": round(agg["ece_15_bins"]["mean"], 4),
            "oof_ece15_sd": round(agg["ece_15_bins"]["sd"], 4),
            "insample_ece15_mean": round(ref["ece_15_bins"]["mean"], 4),
            "oof_brier_mean": round(agg["brier"]["mean"], 4),
            "oof_brier_sd": round(agg["brier"]["sd"], 4),
            "insample_brier_mean": round(ref["brier"]["mean"], 4),
            "oof_nll_mean": round(agg["nll"]["mean"], 4),
            "oof_nll_sd": round(agg["nll"]["sd"], 4),
            "insample_nll_mean": round(ref["nll"]["mean"], 4),
        })

    # Paired cluster bootstrap (5,000 draws) on concatenated OOF for Soft 20 - Hard 20 and Soft 20 - PAC
    unique_groups = sorted(set(gids))
    group_to_idx = defaultdict(list)
    for idx, g in enumerate(gids):
        group_to_idx[g].append(idx)
    group_idx_list = [np.array(group_to_idx[g], dtype=int) for g in unique_groups]
    rng = np.random.default_rng(20261218)
    B = 5000
    contrasts = {}
    pairs = [
        ("linear_20_soft_minus_replace", "linear_20_soft", "linear_20_replace"),
        ("linear_20_soft_minus_pac", "linear_20_soft", PAC_ARM),
        ("linear_20_soft_minus_linear", "linear_20_soft", LINEAR),
        ("pac_20_soft_minus_pac", "pac_20_soft", PAC_ARM),
    ]
    boot_draws = {name: {m: np.zeros(B) for m in ("macro_f1", "ece_15_bins", "brier", "nll")} for name, _, _ in pairs}
    for b in range(B):
        chosen = rng.integers(0, len(group_idx_list), size=len(group_idx_list))
        idx = np.concatenate([group_idx_list[i] for i in chosen])
        g_b = gold[idx]
        for cname, a_name, b_name in pairs:
            d_mf1, d_ece, d_bri, d_nll = [], [], [], []
            for s in SEEDS:
                ma = extended_metrics(g_b, oof_probs_by_seed[s][a_name][idx])
                mb = extended_metrics(g_b, oof_probs_by_seed[s][b_name][idx])
                d_mf1.append(ma["macro_f1"] - mb["macro_f1"])
                d_ece.append(ma["ece_15_bins"] - mb["ece_15_bins"])
                d_bri.append(ma["brier"] - mb["brier"])
                d_nll.append(ma["nll"] - mb["nll"])
            boot_draws[cname]["macro_f1"][b] = float(np.mean(d_mf1))
            boot_draws[cname]["ece_15_bins"][b] = float(np.mean(d_ece))
            boot_draws[cname]["brier"][b] = float(np.mean(d_bri))
            boot_draws[cname]["nll"][b] = float(np.mean(d_nll))

    for cname, a_name, b_name in pairs:
        contrasts[cname] = {}
        for m in ("macro_f1", "ece_15_bins", "brier", "nll"):
            point = float(np.mean([scores_by_seed[s][a_name][m] - scores_by_seed[s][b_name][m] for s in SEEDS]))
            lo, hi = np.percentile(boot_draws[cname][m], [2.5, 97.5])
            contrasts[cname][m] = {"point_diff": round(point, 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)}

    # Temperature stability summary across 5 folds x 5 seeds
    temp_summary = {}
    for arm in ext.ARMS:
        all_t = [t for s in SEEDS for t in fold_temps[s][arm]]
        within_seed_sds = [statistics.stdev(fold_temps[s][arm]) for s in SEEDS]
        temp_summary[arm] = {
            "mean": round(statistics.mean(all_t), 4),
            "sd_all25": round(statistics.stdev(all_t), 4),
            "mean_within_seed_fold_sd": round(statistics.mean(within_seed_sds), 4),
        }

    write_csv(OUT_DIR / "ct02_oof_calibration_work_dev.csv", csv_rows, list(csv_rows[0].keys()))
    res = {
        "scope": "Work DEV (N=2,120), 5-fold StratifiedGroupKFold OOF for T and tau (on frozen checkpoints); ECE-15/Brier/NLL computed on concatenated OOF per seed (NOT averaged per fold).",
        "summary": summary,
        "paired_bootstrap_5000": contrasts,
        "temperature_stability": temp_summary,
        "work_fold_support": work_fold_rows,
    }
    write_json(OUT_DIR / "ct02_oof_calibration_work_dev.json", res)
    print("  CT-02 OOF Calibration summary:")
    for r in csv_rows:
        print(f"    {r['system']:20s}: F1={r['oof_macro_f1_mean']:.4f} | OOF_ECE={r['oof_ece15_mean']:.4f} (in={r['insample_ece15_mean']:.4f}) | OOF_Brier={r['oof_brier_mean']:.4f} | OOF_NLL={r['oof_nll_mean']:.4f}", flush=True)
    print("  CT-02 OOF Soft 20 - Replace 20 95% CI:", contrasts["linear_20_soft_minus_replace"], flush=True)
    return res


def eval_cm_metrics(gold: np.ndarray, pred: np.ndarray) -> dict:
    cm = np.zeros((3, 3), dtype=int)
    for g, p in zip(gold, pred):
        cm[g, p] += 1
    sup = cm.sum(1)
    prd = cm.sum(0)
    f1 = np.array([2 * cm[i, i] / max(1, sup[i] + prd[i]) for i in range(3)])
    harm_tp = cm[1:, 1:].sum()
    bin_f1 = 0.5 * (f1[0] + 2 * harm_tp / max(1, sup[1:].sum() + prd[1:].sum()))
    F = int(cm[0, 1] + cm[0, 2])
    D = int(cm[1, 0] + cm[2, 0])
    S = int(cm[1, 2] + cm[2, 1])
    return {
        "macro_f1": float(f1.mean()),
        "binary_macro_f1": float(bin_f1),
        "clean_f1": float(f1[0]),
        "offensive_f1": float(f1[1]),
        "hate_f1": float(f1[2]),
        "clean_fpr": float(F / max(1, sup[0])),
        "off_to_clean": float(cm[1, 0] / max(1, sup[1])),
        "harm_miss": float(D / max(1, sup[1] + sup[2])),
        "harm_swap": float(S / max(1, sup[1] + sup[2])),
        "F_count": F,
        "D_count": D,
        "S_count": S,
        "cm": cm.tolist(),
    }


def eval_prior_standardized(cm: np.ndarray, target_prior: np.ndarray) -> dict:
    """Row-normalize cm to P(pred|true) and weight rows by target_prior (summing to 1,000 standardized rows)."""
    row_rates = cm / np.maximum(1, cm.sum(1, keepdims=True))
    std_cm = row_rates * (target_prior[:, None] * 1000.0)
    sup = std_cm.sum(1)
    prd = std_cm.sum(0)
    f1 = np.array([2 * std_cm[i, i] / max(1e-12, sup[i] + prd[i]) for i in range(3)])
    harm_tp = std_cm[1:, 1:].sum()
    bin_f1 = 0.5 * (f1[0] + 2 * harm_tp / max(1e-12, sup[1:].sum() + prd[1:].sum()))
    return {
        "std_macro_f1": float(f1.mean()),
        "std_binary_macro_f1": float(bin_f1),
        "std_off_f1": float(f1[1]),
        "std_clean_fpr": float((std_cm[0, 1] + std_cm[0, 2]) / max(1e-12, sup[0])),
        "std_off_to_clean": float(std_cm[1, 0] / max(1e-12, sup[1])),
        "std_F_per_1000": float(std_cm[0, 1] + std_cm[0, 2]),
        "std_D_per_1000": float(std_cm[1, 0] + std_cm[2, 0]),
        "std_S_per_1000": float(std_cm[1, 2] + std_cm[2, 1]),
    }


def fit_vector_bias_calibration(probs: np.ndarray, gold: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit scalar temperature T + class bias vector b (4 params, sum(b)=0) on source DEV via NLL so empirical mean posterior matches source DEV prior."""
    eps = 1e-12
    logp = np.log(np.clip(probs, eps, 1.0))

    def loss(params):
        log_t = params[0]
        b = np.array([params[1], params[2], -(params[1] + params[2])])
        t = np.exp(log_t)
        logits = logp / t + b[None, :]
        logits = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        p = ex / ex.sum(axis=1, keepdims=True)
        return -float(np.mean(np.log(np.clip(p[np.arange(len(gold)), gold], eps, 1.0))))

    res = minimize(loss, x0=np.array([0.0, 0.0, 0.0]), method="BFGS")
    t = float(np.clip(np.exp(res.x[0]), 0.2, 5.0))
    b = np.array([res.x[1], res.x[2], -(res.x[1] + res.x[2])], dtype=np.float64)
    return t, b


def apply_vector_bias(probs: np.ndarray, t: float, b: np.ndarray) -> np.ndarray:
    eps = 1e-12
    logits = np.log(np.clip(probs, eps, 1.0)) / t + b[None, :]
    logits = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / ex.sum(axis=1, keepdims=True)


def adjust_prior(probs: np.ndarray, pi_src: np.ndarray, pi_tgt: np.ndarray) -> np.ndarray:
    ratio = np.clip(pi_tgt, 1e-9, 1.0) / np.clip(pi_src, 1e-9, 1.0)
    adj = probs * ratio[None, :]
    return adj / np.maximum(1e-12, adj.sum(axis=1, keepdims=True))


def saerens_em(probs_unlabeled: np.ndarray, pi_src: np.ndarray, max_iter: int = 200, tol: float = 1e-6) -> tuple[np.ndarray, int, bool]:
    """Saerens et al. (2002) EM algorithm estimating target class prior from unlabeled target probabilities."""
    pi_cur = np.array(pi_src, dtype=np.float64).copy()
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        post = adjust_prior(probs_unlabeled, pi_src, pi_cur)
        pi_new = post.mean(axis=0)
        if np.max(np.abs(pi_new - pi_cur)) < tol:
            pi_cur = pi_new
            converged = True
            break
        pi_cur = pi_new
    return pi_cur, it, converged


def bbse_estimate(src_gold: np.ndarray, src_pred: np.ndarray, tgt_pred: np.ndarray, pi_src_dev: np.ndarray) -> tuple[np.ndarray, float]:
    """Lipton et al. (2018) Hard-BBSE: C_{j,i} = P_s(y_hat=j, y=i), w = C^{-1} mu_tgt, pi_tgt = w * pi_s."""
    C = np.zeros((3, 3), dtype=np.float64)
    for g, p in zip(src_gold, src_pred):
        C[p, g] += 1.0
    C /= len(src_gold)
    cond = float(np.linalg.cond(C))
    mu_t = np.bincount(tgt_pred, minlength=3).astype(np.float64) / len(tgt_pred)
    w = np.linalg.solve(C, mu_t)
    w = np.clip(w, 1e-4, None)
    pi_est = w * pi_src_dev
    pi_est = pi_est / pi_est.sum()
    return pi_est, cond


def run_ct04_label_shift() -> dict:
    """CT-04 (G07): Complete label-shift & prior-sensitivity analysis on 5-seed PAC bidirectional transfer."""
    print("=== Step 2.3: Running CT-04 (Label-Shift: Row-Norm, Oracle Naive vs CB-DRW-Corrected, OOF BBSE, OOF Saerens EM) ===", flush=True)
    # Exact TRAIN class priors from verified ledger
    pi_train = {
        "social": np.array([15105, 788, 1294], dtype=np.float64) / 17187.0,
        "work": np.array([10326, 3331, 3256], dtype=np.float64) / 16913.0,
    }
    avg_train_prior = 0.5 * (pi_train["social"] + pi_train["work"])
    unif_prior = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])

    # Load native & cross PAC DEV predictions (sorted by row_id)
    old_c, ext_c, m_c = p16.master_config(), ext.master_config(), matched_cfg()
    dev_meta = {}
    native_probs = {"social": {}, "work": {}}
    cross_probs = {"social_to_work": {}, "work_to_social": {}}

    for s in SEEDS:
        # Native Social
        s_rows = sorted(load_jsonl(matched_run_folder(m_c, PAC, s) / "dev_predictions.jsonl"), key=lambda r: r["row_id"])
        # Native Work
        w_folder = ext.run_folder(ext_c, PAC, s) if (PAC, s) in ext.PLAN else p16.run_folder(old_c, PAC, s)
        w_rows = sorted(load_jsonl(w_folder / "dev_predictions.jsonl"), key=lambda r: r["row_id"])
        # Cross
        s2w_rows = sorted(load_jsonl(CROSS_DIR / f"social_to_work_seed{s}.jsonl"), key=lambda r: r["row_id"])
        w2s_rows = sorted(load_jsonl(CROSS_DIR / f"work_to_social_seed{s}.jsonl"), key=lambda r: r["row_id"])
        if s == SEEDS[0]:
            dev_meta["social"] = s_rows
            dev_meta["work"] = w_rows
        assert [r["row_id"] for r in s2w_rows] == [r["row_id"] for r in dev_meta["work"]]
        assert [r["row_id"] for r in w2s_rows] == [r["row_id"] for r in dev_meta["social"]]
        native_probs["social"][s] = np.asarray([r["probabilities"] for r in s_rows], dtype=np.float64)
        native_probs["work"][s] = np.asarray([r["probabilities"] for r in w_rows], dtype=np.float64)
        cross_probs["social_to_work"][s] = np.asarray([r["probabilities"] for r in s2w_rows], dtype=np.float64)
        cross_probs["work_to_social"][s] = np.asarray([r["probabilities"] for r in w2s_rows], dtype=np.float64)

    gold = {dom: np.array([r["gold"] for r in dev_meta[dom]], dtype=int) for dom in ("social", "work")}
    gids = {dom: [r["group_id"] for r in dev_meta[dom]] for dom in ("social", "work")}
    folds = {dom: build_group_folds(gids[dom], gold[dom], n_splits=5) for dom in ("social", "work")}
    pi_dev = {dom: np.bincount(gold[dom], minlength=3).astype(np.float64) / len(gold[dom]) for dom in ("social", "work")}

    # Save Social fold support alongside Work fold support
    fold_rows = []
    for dom in ("social", "work"):
        for k in range(5):
            m = folds[dom] == k
            cnt = np.bincount(gold[dom][m], minlength=3)
            fold_rows.append({"domain": dom, "fold": k, "total": int(m.sum()), "unique_groups": len(set(g for g, fl in zip(gids[dom], m) if fl)), "CLEAN": int(cnt[0]), "OFFENSIVE": int(cnt[1]), "HATE": int(cnt[2])})
    write_csv(OUT_DIR / "ct01_ct04_fold_support.csv", fold_rows, list(fold_rows[0].keys()))

    results = {}
    csv_out = []

    for src, dst in (("social", "work"), ("work", "social")):
        dir_key = f"{src}_to_{dst}"
        methods = [
            "0_native_target_baseline",
            "1_zeroshot_unadjusted",
            "2a_oracle_naive_train_prior_CBDRW_trap",
            "2b_oracle_temp_empirical_src_prior",
            "2c_oracle_vecbias_corrected",
            "3_unsupervised_BBSE_OOF",
            "4_unsupervised_SaerensEM_OOF_corrected",
        ]
        per_seed = {m: [] for m in methods}
        std_eval = {"native_unif": [], "cross_unif": [], "native_avg": [], "cross_avg": []}
        est_priors = {"bbse": [], "em": []}
        diag = {"bbse_cond": [], "em_iters": [], "em_converged": []}

        for s in SEEDS:
            p_src_dev = native_probs[src][s]
            p_tgt_native = native_probs[dst][s]
            p_cross = cross_probs[dir_key][s]
            g_src, g_dst = gold[src], gold[dst]
            f_dst = folds[dst]

            # 0. Native & 1. Unadjusted zero-shot
            m_nat = eval_cm_metrics(g_dst, p_tgt_native.argmax(1))
            m_zs = eval_cm_metrics(g_dst, p_cross.argmax(1))
            per_seed["0_native_target_baseline"].append(m_nat)
            per_seed["1_zeroshot_unadjusted"].append(m_zs)

            # Evaluation prior standardization (no decision change)
            std_eval["native_unif"].append(eval_prior_standardized(np.array(m_nat["cm"]), unif_prior))
            std_eval["cross_unif"].append(eval_prior_standardized(np.array(m_zs["cm"]), unif_prior))
            std_eval["native_avg"].append(eval_prior_standardized(np.array(m_nat["cm"]), avg_train_prior))
            std_eval["cross_avg"].append(eval_prior_standardized(np.array(m_zs["cm"]), avg_train_prior))

            # Fit source calibration ONCE on source DEV (0% leakage into dst)
            T_s = fit_temperature_nll(p_src_dev, g_src)
            p_src_cal = temp_scale(p_src_dev, T_s)
            p_cross_cal = temp_scale(p_cross, T_s)
            pi_s_emp = p_src_cal.mean(axis=0)

            T_vb, b_vb = fit_vector_bias_calibration(p_src_dev, g_src)
            p_src_vb = apply_vector_bias(p_src_dev, T_vb, b_vb)
            p_cross_vb = apply_vector_bias(p_cross, T_vb, b_vb)
            pi_s_vb = p_src_vb.mean(axis=0)  # closely matches pi_dev[src]!

            # 2a. Oracle naive (CB-DRW double-correction trap!)
            p_2a = adjust_prior(p_cross_cal, pi_train[src], pi_train[dst])
            m_2a = eval_cm_metrics(g_dst, p_2a.argmax(1))
            m_2a["changed_vs_zs"] = int((p_2a.argmax(1) != p_cross.argmax(1)).sum())
            per_seed["2a_oracle_naive_train_prior_CBDRW_trap"].append(m_2a)

            # 2b. Oracle with empirical source prior (correcting CB-DRW shift)
            p_2b = adjust_prior(p_cross_cal, pi_s_emp, pi_train[dst])
            m_2b = eval_cm_metrics(g_dst, p_2b.argmax(1))
            m_2b["changed_vs_zs"] = int((p_2b.argmax(1) != p_cross.argmax(1)).sum())
            per_seed["2b_oracle_temp_empirical_src_prior"].append(m_2b)

            # 2c. Oracle with vector/bias calibration on source DEV
            p_2c = adjust_prior(p_cross_vb, pi_s_vb, pi_train[dst])
            m_2c = eval_cm_metrics(g_dst, p_2c.argmax(1))
            m_2c["changed_vs_zs"] = int((p_2c.argmax(1) != p_cross.argmax(1)).sum())
            per_seed["2c_oracle_vecbias_corrected"].append(m_2c)

            # 3. Unsupervised BBSE (5-fold OOF on unlabeled target folds!)
            pred_bbse = np.zeros(len(g_dst), dtype=int)
            pred_em = np.zeros(len(g_dst), dtype=int)
            seed_bbse_pis, seed_em_pis = [], []
            for k in range(5):
                adapt_mask = f_dst != k   # 4 unlabeled target folds
                eval_mask = f_dst == k    # held-out target fold k
                # BBSE (hard confusion matrix of CB-DRW classifier on source DEV -> immune to CB-DRW!)
                pi_bbse, cond = bbse_estimate(g_src, p_src_dev.argmax(1), p_cross[adapt_mask].argmax(1), pi_dev[src])
                diag["bbse_cond"].append(cond)
                seed_bbse_pis.append(pi_bbse)
                # Apply estimated pi_bbse using vector-bias calibrated posteriors (consistent source prior pi_s_vb)
                p_bbse_k = adjust_prior(p_cross_vb[eval_mask], pi_s_vb, pi_bbse)
                pred_bbse[eval_mask] = p_bbse_k.argmax(1)

                # Saerens EM on vector-bias calibrated unlabeled target probs (CB-DRW-corrected!)
                pi_em, n_it, conv = saerens_em(p_cross_vb[adapt_mask], pi_s_vb)
                diag["em_iters"].append(n_it)
                diag["em_converged"].append(conv)
                seed_em_pis.append(pi_em)
                p_em_k = adjust_prior(p_cross_vb[eval_mask], pi_s_vb, pi_em)
                pred_em[eval_mask] = p_em_k.argmax(1)

            est_priors["bbse"].append(np.mean(seed_bbse_pis, axis=0).tolist())
            est_priors["em"].append(np.mean(seed_em_pis, axis=0).tolist())

            m_3 = eval_cm_metrics(g_dst, pred_bbse)
            m_3["changed_vs_zs"] = int((pred_bbse != p_cross.argmax(1)).sum())
            per_seed["3_unsupervised_BBSE_OOF"].append(m_3)

            m_4 = eval_cm_metrics(g_dst, pred_em)
            m_4["changed_vs_zs"] = int((pred_em != p_cross.argmax(1)).sum())
            per_seed["4_unsupervised_SaerensEM_OOF_corrected"].append(m_4)

        # Aggregate
        dir_summary = {}
        for m in methods:
            rows_m = per_seed[m]
            agg = {}
            for k in ("macro_f1", "binary_macro_f1", "offensive_f1", "clean_fpr", "off_to_clean", "harm_miss", "harm_swap", "F_count", "D_count", "S_count"):
                vals = [r[k] for r in rows_m]
                agg[k] = {"mean": round(statistics.mean(vals), 4), "sd": round(statistics.stdev(vals), 4)}
            dir_summary[m] = agg
            csv_out.append({
                "direction": dir_key,
                "method": m,
                "macro_f1_mean": agg["macro_f1"]["mean"],
                "macro_f1_sd": agg["macro_f1"]["sd"],
                "binary_f1_mean": agg["binary_macro_f1"]["mean"],
                "off_f1_mean": agg["offensive_f1"]["mean"],
                "clean_fpr_pct": round(100.0 * agg["clean_fpr"]["mean"], 2),
                "off_to_clean_pct": round(100.0 * agg["off_to_clean"]["mean"], 2),
                "harm_miss_pct": round(100.0 * agg["harm_miss"]["mean"], 2),
                "harm_swap_pct": round(100.0 * agg["harm_swap"]["mean"], 2),
                "F_mean": round(agg["F_count"]["mean"], 1),
                "D_mean": round(agg["D_count"]["mean"], 1),
                "S_mean": round(agg["S_count"]["mean"], 1),
            })

        std_summary = {}
        for sk, srows in std_eval.items():
            std_summary[sk] = {k: round(statistics.mean(r[k] for r in srows), 4) for k in srows[0]}

        results[dir_key] = {
            "true_src_train_prior": [round(x, 4) for x in pi_train[src]],
            "true_dst_train_prior": [round(x, 4) for x in pi_train[dst]],
            "true_dst_dev_prior": [round(x, 4) for x in pi_dev[dst]],
            "mean_bbse_est_prior": [round(x, 4) for x in np.mean(est_priors["bbse"], axis=0)],
            "mean_em_est_prior": [round(x, 4) for x in np.mean(est_priors["em"], axis=0)],
            "bbse_max_cond_num": round(max(diag["bbse_cond"]), 2),
            "em_all_converged": all(diag["em_converged"]),
            "em_mean_iters": round(statistics.mean(diag["em_iters"]), 1),
            "methods": dir_summary,
            "evaluation_prior_standardization": std_summary,
        }

    write_csv(OUT_DIR / "ct04_prior_sensitivity.csv", csv_out, list(csv_out[0].keys()))
    write_json(OUT_DIR / "ct04_prior_sensitivity.json", results)
    print("  CT-04 Label-Shift Summary:")
    for r in csv_out:
        print(f"    {r['direction']:14s} | {r['method']:40s}: F1={r['macro_f1_mean']:.4f} | OFF={r['off_f1_mean']:.4f} | FPR={r['clean_fpr_pct']:5.1f}% | O->C={r['off_to_clean_pct']:5.1f}% | Miss={r['harm_miss_pct']:5.1f}%", flush=True)
    return results


def build_ct06_error_coding_kit() -> dict:
    """CT-06 (G09): Stratified sample of 100 unique-group errors per direction (seed 42 + 5-seed consensus) + Codebook + 2 blind Excel workbooks."""
    print("=== Step 2.4: Building CT-06 Blind 200-Error Coding Kit (G09) ===", flush=True)
    KIT_DIR.mkdir(parents=True, exist_ok=True)

    # Load raw texts from processed DEV jsonls
    social_text = {r["row_id"]: r["text"] for r in load_jsonl(ROOT / "data/processed/pilot_v1/dev.jsonl")}
    work_text = {}
    # Match work row_ids to original review text via vicorpreviews_v1/dev.jsonl
    for r in load_jsonl(ROOT / "data/processed/vicorpreviews_v1/dev.jsonl"):
        rid = r.get("row_id")
        txt = r.get("text") or r.get("raw_text") or r.get("review") or r.get("model_text")
        if rid:
            work_text[rid] = txt
    # Fallback: load raw dev csv by index if row_id is "vicorpreviews/dev:<idx>"
    if not work_text:
        with (ROOT / "data/raw/vicorpreviews_received_20261011/hsd_dataset_dev.csv").open(encoding="utf-8-sig") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                work_text[f"vicorpreviews/dev:{idx}"] = row["review"]

    rng = np.random.default_rng(20261218)
    master_rows = []
    sheet_data = {}

    for direction, text_map, sheet_name in (
        ("work_to_social", social_text, "ViHSD_100_WorkToSocial"),
        ("social_to_work", work_text, "ViCorp_100_SocialToWork"),
    ):
        # Load all 5 seeds
        by_seed = {s: {r["row_id"]: r for r in load_jsonl(CROSS_DIR / f"{direction}_seed{s}.jsonl")} for s in SEEDS}
        s42 = by_seed[42]

        # Collect all seed-42 errors grouped by group_id (at most 1 row per group_id!)
        err_by_subtype = defaultdict(list)
        seen_groups = set()
        for rid in sorted(s42.keys()):
            r = s42[rid]
            if r["prediction"] == r["gold"]:
                continue
            gid = r["group_id"]
            if gid in seen_groups:
                continue
            seen_groups.add(gid)
            sub = f"{LABELS[r['gold']]}->{LABELS[r['prediction']]}"
            n_wrong_5 = sum(1 for s in SEEDS if by_seed[s][rid]["prediction"] != by_seed[s][rid]["gold"])
            n_same_pred_5 = sum(1 for s in SEEDS if by_seed[s][rid]["prediction"] == r["prediction"])
            err_by_subtype[sub].append({
                "direction": direction,
                "row_id": rid,
                "group_id": gid,
                "gold_label": LABELS[r["gold"]],
                "pred_label": LABELS[r["prediction"]],
                "error_subtype": sub,
                "error_bucket": "F_false_alarm" if r["gold"] == 0 else ("D_missed_harm" if r["prediction"] == 0 else "S_severity_swap"),
                "n_seeds_wrong": n_wrong_5,
                "n_seeds_same_pred": n_same_pred_5,
                "text": text_map.get(rid, "[MISSING_TEXT]"),
            })

        # Proportional stratified allocation to 100 cases with minimum floor of 5 per subtype (or all if < 5)
        subtypes = sorted(err_by_subtype.keys())
        pop_counts = {st: len(err_by_subtype[st]) for st in subtypes}
        total_err_groups = sum(pop_counts.values())
        target_n = min(100, total_err_groups)
        alloc = {}
        for st in subtypes:
            alloc[st] = min(pop_counts[st], 5)
        rem = target_n - sum(alloc.values())
        # Allocate remainder proportionally to remaining capacity
        if rem > 0:
            cap = {st: pop_counts[st] - alloc[st] for st in subtypes}
            tot_cap = sum(cap.values())
            raw_add = {st: rem * cap[st] / tot_cap for st in subtypes}
            for st in subtypes:
                alloc[st] += int(math.floor(raw_add[st]))
            leftover = target_n - sum(alloc.values())
            for st in sorted(subtypes, key=lambda x: -(raw_add[x] - math.floor(raw_add[x]))):
                if leftover <= 0:
                    break
                if alloc[st] < pop_counts[st]:
                    alloc[st] += 1
                    leftover -= 1

        sampled = []
        for st in subtypes:
            pool = err_by_subtype[st]
            chosen_idx = sorted(rng.choice(len(pool), size=alloc[st], replace=False).tolist())
            weight = pop_counts[st] / max(1, alloc[st])
            for i in chosen_idx:
                item = dict(pool[i])
                item["subtype_pop_groups"] = pop_counts[st]
                item["subtype_sampled"] = alloc[st]
                item["sampling_weight"] = round(weight, 4)
                sampled.append(item)

        # Deterministic shuffle of case display order (so subtypes aren't clustered when coding)
        perm = rng.permutation(len(sampled)).tolist()
        ordered = [sampled[i] for i in perm]
        for idx, item in enumerate(ordered, 1):
            prefix = "WS" if direction == "work_to_social" else "SW"
            item["case_id"] = f"{prefix}-{idx:03d}"
            item["is_pilot_15"] = "YES" if idx <= 15 else "NO"
            master_rows.append(item)
        sheet_data[sheet_name] = {
            "rows": ordered,
            "total_error_groups": total_err_groups,
            "pop_counts": pop_counts,
            "alloc": alloc,
        }
        print(f"  {direction}: sampled {len(ordered)}/{total_err_groups} unique error groups; alloc={alloc}", flush=True)

    # Save private master key CSV (NEVER publish)
    master_cols = ["case_id", "direction", "is_pilot_15", "row_id", "group_id", "gold_label", "pred_label", "error_subtype", "error_bucket", "n_seeds_wrong", "n_seeds_same_pred", "subtype_pop_groups", "subtype_sampled", "sampling_weight"]
    write_csv(KIT_DIR / "CT06_KEY_MASTER_INTERNAL.csv", [{k: r[k] for k in master_cols} for r in master_rows], master_cols)

    # Create 2 identical blind Excel workbooks (Annotator A & Annotator B)
    codes_list = [
        "C1_Domain_Criticism_vs_Attack",
        "C2_Sarcasm_Irony_Indirect",
        "C3_Colloquial_Slang_Profanity_Shift",
        "C4_Boundary_OFF_vs_HATE",
        "C5_Target_Org_vs_Individual",
        "C6_Context_Missing_Short_Text",
        "C7_Quotation_Counterspeech_Negation",
        "C8_Guideline_Ontology_Ambiguity",
        "C9_Possible_Gold_Noise",
        "C10_Truncation_Or_Other",
    ]
    code_formula = '"' + ",".join(codes_list) + '"'

    for fname, annotator_title in (
        ("CT06_Annotator_A_Hoan_BLIND.xlsx", "Annotator A (Hoan)"),
        ("CT06_Annotator_B_Classmate_BLIND.xlsx", "Annotator B (Independent Second Coder)"),
    ):
        wb = openpyxl.Workbook()
        # Sheet 0: Instructions & Codebook
        ws_inst = wb.active
        ws_inst.title = "Huong_Dan_Codebook"
        ws_inst.append(["HƯỚNG DẪN CHẤM MÙ PHÂN TÍCH LỖI (CT-06 / G09)", annotator_title])
        ws_inst.append(["Quy tắc 1", "Đọc độc lập hoàn toàn, KHÔNG trao đổi hay xem file của người còn lại trước khi chốt Vòng 1."])
        ws_inst.append(["Quy tắc 2", "15 dòng đầu tiên mỗi sheet (Is_Pilot_15 = YES) là bộ tập huấn pilot: chấm xong 15 câu đầu thì họp thống nhất cách hiểu codebook rồi mới chấm tiếp 85 câu sau."])
        ws_inst.append(["Quy tắc 3", "Chỉ chọn 1 mã chính (Primary_Error_Code) giải thích nguyên nhân cốt lõi nhất vì sao nhãn mô hình lệch nhãn chuẩn; thêm mã phụ (Secondary_Tag) nếu cần."])
        ws_inst.append(["Quy tắc 4", "Dữ liệu ViCorpReviews là dữ liệu nghiên cứu nội bộ — KHÔNG chia sẻ file ra ngoài, xóa bản sao tạm sau khi hoàn tất phân xử."])
        ws_inst.append([])
        ws_inst.append(["Mã lỗi (Primary_Error_Code)", "Định nghĩa ngắn gọn", "Ví dụ điển hình"])
        code_defs = [
            ("C1_Domain_Criticism_vs_Attack", "Chê bai công ty/quy trình/lương/app gay gắt bị hiểu khác giữa chuẩn xã hội và chuẩn công sở", "Chê quy trình, chê sếp/app 'ngu vãi', 'bóc lột'"),
            ("C2_Sarcasm_Irony_Indirect", "Mỉa mai, châm biếm, nói ngược hoặc chửi bóng gió không dùng từ tục trực tiếp", "Khen đểu công ty, mỉa mai văn hóa gia đình"),
            ("C3_Colloquial_Slang_Profanity_Shift", "Tiếng lóng, chửi thề xã giao/cảm thán (đéo, vãi, vl, cl...) được gán nhãn khác nhau giữa hai miền", "Câu bông đùa có từ tục ở FB là CLEAN nhưng ở Work là OFF/HATE"),
            ("C4_Boundary_OFF_vs_HATE", "Cả hai đều nhận ra có độc hại nhưng ranh giới mức độ OFFENSIVE vs HATE khác nhau", "Chửi nặng cá nhân/sếp: Work gán HATE, Social gán OFFENSIVE"),
            ("C5_Target_Org_vs_Individual", "Khác biệt đối tượng công kích: công kích tổ chức/sản phẩm vs công kích cá nhân/nhóm được bảo vệ", "Chửi công ty/sản phẩm không có đích cá nhân"),
            ("C6_Context_Missing_Short_Text", "Câu quá ngắn, thiếu ngữ cảnh hoặc chỉ là câu cảm thán/trả lời lửng", "Bình luận 2–4 từ khó xác định sắc thái"),
            ("C7_Quotation_Counterspeech_Negation", "Trích dẫn lại lời người khác, phản biện (counter-speech) hoặc phủ định", "Phê phán hành vi kỳ thị nhưng nhắc lại từ nhạy cảm"),
            ("C8_Guideline_Ontology_Ambiguity", "Câu thực sự nằm ở vùng xám giữa hai định nghĩa nhãn, ngay cả con người cũng khó dứt khoát", "Phàn nàn gay gắt vừa giống góp ý vừa giống công kích"),
            ("C9_Possible_Gold_Noise", "Nhãn chuẩn (gold) trong tập dữ liệu gốc có dấu hiệu nhiễu/gán nhầm rõ rệt", "Câu hoàn toàn lịch sự nhưng gold là HATE (hoặc ngược lại)"),
            ("C10_Truncation_Or_Other", "Câu rất dài (>256 token) bị cắt phần chứa từ khóa độc hại, lỗi chính tả/teencode lạ hoặc nguyên nhân khác", "Phần chửi nằm ở cuối bài review rất dài"),
        ]
        for row in code_defs:
            ws_inst.append(list(row))
        ws_inst.column_dimensions["A"].width = 36
        ws_inst.column_dimensions["B"].width = 65
        ws_inst.column_dimensions["C"].width = 50

        header_fill = PatternFill("solid", fgColor="1F4E79")
        header_font = Font(bold=True, color="FFFFFF")
        pilot_fill = PatternFill("solid", fgColor="FFF2CC")

        for sheet_name in ("ViHSD_100_WorkToSocial", "ViCorp_100_SocialToWork"):
            ws = wb.create_sheet(title=sheet_name)
            headers = ["Case_ID", "Is_Pilot_15", "Comment_Text", "Gold_Label", "Model_Predicted", "Primary_Error_Code", "Secondary_Tag", "Confidence_Coder (High/Med/Low)", "Notes"]
            ws.append(headers)
            for col_i in range(1, len(headers) + 1):
                cell = ws.cell(row=1, column=col_i)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

            rows = sheet_data[sheet_name]["rows"]
            for r_idx, item in enumerate(rows, start=2):
                ws.append([item["case_id"], item["is_pilot_15"], item["text"], item["gold_label"], item["pred_label"], "", "", "", ""])
                ws.cell(row=r_idx, column=3).alignment = Alignment(wrap_text=True, vertical="top")
                if item["is_pilot_15"] == "YES":
                    ws.cell(row=r_idx, column=2).fill = pilot_fill

            dv_code = DataValidation(type="list", formula1="=Huong_Dan_Codebook!$A$8:$A$17", allow_blank=True)
            dv_conf = DataValidation(type="list", formula1='"High,Medium,Low"', allow_blank=True)
            ws.add_data_validation(dv_code)
            ws.add_data_validation(dv_conf)
            dv_code.add(f"F2:F{len(rows)+1}")
            dv_code.add(f"G2:G{len(rows)+1}")
            dv_conf.add(f"H2:H{len(rows)+1}")

            ws.column_dimensions["A"].width = 11
            ws.column_dimensions["B"].width = 12
            ws.column_dimensions["C"].width = 72
            ws.column_dimensions["D"].width = 14
            ws.column_dimensions["E"].width = 16
            ws.column_dimensions["F"].width = 34
            ws.column_dimensions["G"].width = 28
            ws.column_dimensions["H"].width = 18
            ws.column_dimensions["I"].width = 32
            ws.freeze_panes = "A2"

        wb.save(KIT_DIR / fname)

    # Save concise summary JSON
    kit_summary = {
        "scope": "Private blind error-coding kit (100 unique error groups per direction, seed 42, with 5-seed consensus stored in internal master key only).",
        "do_not_redistribute": True,
        "work_to_social": {k: v for k, v in sheet_data["ViHSD_100_WorkToSocial"].items() if k != "rows"},
        "social_to_work": {k: v for k, v in sheet_data["ViCorp_100_SocialToWork"].items() if k != "rows"},
        "files": [
            "CT06_Annotator_A_Hoan_BLIND.xlsx",
            "CT06_Annotator_B_Classmate_BLIND.xlsx",
            "CT06_KEY_MASTER_INTERNAL.csv",
        ],
    }
    write_json(KIT_DIR / "ct06_sampling_summary.json", kit_summary)
    print(f"  [OK] Saved 2 blind Excel workbooks + master key to {KIT_DIR}", flush=True)
    return kit_summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_cross_domain_dev_probs()
    run_ct02_oof_calibration()
    run_ct04_label_shift()
    build_ct06_error_coding_kit()
    print("\n=== PHASE 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
