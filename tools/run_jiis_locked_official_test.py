"""LOCKED SINGLE-PASS 5-SEED OFFICIAL TEST EVALUATION (G01, G02, G03, G07, G08).
Zero retraining. Zero parameter tuning on TEST. All temperatures T, routing cutoffs tau,
and unsupervised label-shift priors (BBSE/Saerens EM) are fitted strictly on DEV/TRAIN only.
Includes 3-seed historical parity regression check against P20 Table 9 (ViCorpReviews TEST).
Transparency note: official test splits were previously examined during 3-seed baseline work (P18/P20);
this locked 5-seed pass provides protocol-matched evaluation rather than an unseen prospective holdout.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from pyvi import ViTokenizer
from scipy.optimize import minimize
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src import full_data_benchmark as p16, review_extension as ext
from src.full_data_benchmark import build_model, configure_runtime
from src.matched_transfer import PAC, master_config as matched_cfg, run_folder as matched_run_folder, selected, workplace
from src.train import autocast
from tools.audit_common import read_csv, read_json, sha256, text_id, text_key, write_csv, write_json
from tools.evaluate_calibration_controlled_cascade_v3_20261123 import (
    apply_controlled_online_cascade, extended_metrics, fit_temperature_nll, shannon_entropy, temp_scale,
)

AUDIT_DIR = ROOT / "audits" / "jiis_revision_20261218"
OUT_DIR = AUDIT_DIR / "official_test_locked"
PROB_CACHE = OUT_DIR / "prob_cache_private"
WAVE3_DIR = ROOT / "experiments" / "jiis_revision_20261218" / "wave3_social_multibackbone"
CROSS_DEV_DIR = AUDIT_DIR / "dev_cross_probs"

SEEDS = [42, 2024, 3407, 1234, 5678]
VICORP_MAP = {"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2}
LABELS = ["CLEAN", "OFFENSIVE", "HATE"]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class TextTensorDataset(torch.utils.data.Dataset):
    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict:
        return {"input_ids": self.input_ids[idx], "attention_mask": self.attention_mask[idx]}


def encode_texts(texts: list[str], tok, max_len: int = 256) -> TextTensorDataset:
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return TextTensorDataset(enc["input_ids"], enc["attention_mask"])


def infer_probs(model: torch.nn.Module, ds: TextTensorDataset, cfg: dict, device: torch.device, batch_size: int = 32) -> np.ndarray:
    model.eval()
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    out = []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            with autocast(cfg, device):
                logits = model(ids, mask)["main"]
            out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def full_metrics(gold: np.ndarray, probs: np.ndarray) -> dict:
    m = extended_metrics(gold, probs)
    pred = probs.argmax(1)
    cm = np.zeros((3, 3), dtype=int)
    for g, p in zip(gold, pred):
        cm[g, p] += 1
    sup, prd = cm.sum(1), cm.sum(0)
    harm_tp = cm[1:, 1:].sum()
    bin_f1 = 0.5 * (m["clean_f1"] + 2 * harm_tp / max(1, sup[1:].sum() + prd[1:].sum()))
    F = int(cm[0, 1] + cm[0, 2])
    D = int(cm[1, 0] + cm[2, 0])
    S = int(cm[1, 2] + cm[2, 1])
    m.update({
        "binary_macro_f1": float(bin_f1),
        "off_to_clean": float(cm[1, 0] / max(1, sup[1])),
        "hate_to_clean": float(cm[2, 0] / max(1, sup[2])),
        "off_to_hate": float(cm[1, 2] / max(1, sup[1])),
        "hate_to_off": float(cm[2, 1] / max(1, sup[2])),
        "harm_miss": float(D / max(1, sup[1] + sup[2])),
        "harm_swap": float(S / max(1, sup[1] + sup[2])),
        "F_count": F, "D_count": D, "S_count": S,
        "cm": cm.tolist(),
    })
    return m


def transitions(gold: np.ndarray, first: np.ndarray, final: np.ndarray, mask: np.ndarray) -> dict:
    before, after = first.argmax(1), final.argmax(1)
    changed = before != after
    fixed = (before != gold) & (after == gold)
    harmed = (before == gold) & (after != gold)
    w2w = changed & ~fixed & ~harmed
    calls = int(mask.sum())
    return {
        "calls": calls,
        "call_rate": float(mask.mean()),
        "changed": int(changed.sum()),
        "fixed": int(fixed.sum()),
        "harmed": int(harmed.sum()),
        "wrong_to_wrong": int(w2w.sum()),
        "net_rescues": int(fixed.sum()) - int(harmed.sum()),
        "net_per_100_calls": round(100.0 * (int(fixed.sum()) - int(harmed.sum())) / max(1, calls), 2),
    }


def paired_cluster_bootstrap(gold: np.ndarray, group_ids: list[str], probs_a_by_seed: dict[int, np.ndarray], probs_b_by_seed: dict[int, np.ndarray], metrics_keys: tuple[str, ...], B: int = 5000, seed: int = 20261219) -> dict:
    group_to_idx = defaultdict(list)
    for i, g in enumerate(group_ids):
        group_to_idx[g].append(i)
    groups = [np.array(group_to_idx[g], dtype=int) for g in sorted(group_to_idx)]
    rng = np.random.default_rng(seed)
    draws = {k: np.zeros(B) for k in metrics_keys}
    seeds = sorted(probs_a_by_seed.keys())
    for b in range(B):
        chosen = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in chosen])
        g_b = gold[idx]
        for k in metrics_keys:
            ds = []
            for s in seeds:
                ma = extended_metrics(g_b, probs_a_by_seed[s][idx])
                mb = extended_metrics(g_b, probs_b_by_seed[s][idx])
                ds.append(ma[k] - mb[k])
            draws[k][b] = float(np.mean(ds))
    out = {}
    for k in metrics_keys:
        pt = float(np.mean([extended_metrics(gold, probs_a_by_seed[s])[k] - extended_metrics(gold, probs_b_by_seed[s])[k] for s in seeds]))
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        out[k] = {"point_diff": round(pt, 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)}
    return out


# Label-shift helpers (same validated math as CT-04)
def fit_vector_bias_calibration(probs: np.ndarray, gold: np.ndarray) -> tuple[float, np.ndarray]:
    eps = 1e-12
    logp = np.log(np.clip(probs, eps, 1.0))

    def loss(params):
        t = np.exp(params[0])
        b = np.array([params[1], params[2], -(params[1] + params[2])])
        logits = logp / t + b[None, :]
        logits = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        p = ex / ex.sum(axis=1, keepdims=True)
        return -float(np.mean(np.log(np.clip(p[np.arange(len(gold)), gold], eps, 1.0))))

    res = minimize(loss, x0=np.array([0.0, 0.0, 0.0]), method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.2, 5.0)), np.array([res.x[1], res.x[2], -(res.x[1] + res.x[2])], dtype=np.float64)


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


def saerens_em(probs_unlabeled: np.ndarray, pi_src: np.ndarray, max_iter: int = 200, tol: float = 1e-6) -> np.ndarray:
    pi_cur = np.array(pi_src, dtype=np.float64).copy()
    for _ in range(max_iter):
        post = adjust_prior(probs_unlabeled, pi_src, pi_cur)
        pi_new = post.mean(axis=0)
        if np.max(np.abs(pi_new - pi_cur)) < tol:
            return pi_new
        pi_cur = pi_new
    return pi_cur


def bbse_estimate(src_gold: np.ndarray, src_pred: np.ndarray, tgt_pred: np.ndarray, pi_src_dev: np.ndarray) -> np.ndarray:
    C = np.zeros((3, 3), dtype=np.float64)
    for g, p in zip(src_gold, src_pred):
        C[p, g] += 1.0
    C /= len(src_gold)
    mu_t = np.bincount(tgt_pred, minlength=3).astype(np.float64) / len(tgt_pred)
    w = np.clip(np.linalg.solve(C, mu_t), 1e-4, None)
    pi_est = w * pi_src_dev
    return pi_est / pi_est.sum()


def main() -> None:
    t_start = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROB_CACHE.mkdir(parents=True, exist_ok=True)

    old_c, ext_c, m_c = p16.master_config(), ext.master_config(), matched_cfg()
    device = torch.device("cuda")

    # 1. Load Official TEST splits & exact 5,702 mask
    print("=== 1. Loading Official TEST splits & verifying 5,702 no-overlap mask ===", flush=True)
    _, work_test_csv = read_csv(ROOT / "data/raw/vicorpreviews_received_20261011/hsd_dataset_test.csv")
    work_test_raw = [r["review"] for r in work_test_csv]
    work_test_seg = [ViTokenizer.tokenize(t) for t in work_test_raw]
    work_test_gold = np.array([VICORP_MAP[r["category"].strip()] for r in work_test_csv], dtype=int)
    work_test_groups = [text_id(text_key(t, "nfc_lower")) for t in work_test_raw]
    assert len(work_test_gold) == 2122

    _, soc_train_raw_csv = read_csv(ROOT / "data/source_snapshots/vihsd_legacy/train_preprocessed.csv")
    _, soc_dev_raw_csv = read_csv(ROOT / "data/source_snapshots/vihsd_legacy/dev_preprocessed.csv")
    _, soc_test_csv = read_csv(ROOT / "data/source_snapshots/vihsd_legacy/test_preprocessed.csv")
    legacy_tr_dev = {text_key(r["preprocessed_text"], "whitespace") for r in soc_train_raw_csv + soc_dev_raw_csv if text_key(r["preprocessed_text"], "whitespace")}
    soc_test_noov_mask = np.array([not (bool(text_key(r["preprocessed_text"], "whitespace")) and text_key(r["preprocessed_text"], "whitespace") in legacy_tr_dev) for r in soc_test_csv], dtype=bool)
    assert len(soc_test_csv) == 6680 and int(soc_test_noov_mask.sum()) == 5702, f"Expected 5702, got {int(soc_test_noov_mask.sum())}"

    soc_test_raw = [r["free_text"] for r in soc_test_csv]
    soc_test_seg = [ViTokenizer.tokenize(t or "") for t in soc_test_raw]
    soc_test_gold = np.array([int(r["label_id"]) for r in soc_test_csv], dtype=int)
    soc_test_groups = [text_id(text_key(t, "nfc_lower")) for t in soc_test_raw]

    print(f"  Work TEST: N={len(work_test_gold)}, support={np.bincount(work_test_gold).tolist()}", flush=True)
    print(f"  Social TEST Full: N={len(soc_test_gold)}, support={np.bincount(soc_test_gold).tolist()}", flush=True)
    print(f"  Social TEST No-Overlap: N={int(soc_test_noov_mask.sum())}, support={np.bincount(soc_test_gold[soc_test_noov_mask]).tolist()}", flush=True)

    # 2. Tokenize for all 3 model families (matching exact P16/P20/P21 tokenizers)
    pho_cfg = ext.resolved(ext_c, "phobert_pac")
    viso_cfg = ext.resolved(ext_c, ext.VISO)
    xlmr_cfg = ext.resolved(ext_c, "xlmr_large_linear")
    pho_tok = AutoTokenizer.from_pretrained(pho_cfg["model_name"], revision=pho_cfg["model_revision"], local_files_only=True, use_fast=False)
    viso_tok = AutoTokenizer.from_pretrained(viso_cfg["model_name"], revision=viso_cfg["model_revision"], local_files_only=True)
    xlmr_tok = AutoTokenizer.from_pretrained(xlmr_cfg["model_name"], local_files_only=True, use_fast=True)

    print("=== 2. Encoding Official TEST splits & checking 256-token collisions vs TRAIN ===", flush=True)
    ds_work = {
        "phobert": encode_texts(work_test_seg, pho_tok, 256),
        "visobert": encode_texts(work_test_raw, viso_tok, 256),
        "xlmr": encode_texts(work_test_raw, xlmr_tok, 256),
    }
    ds_soc = {
        "phobert": encode_texts(soc_test_seg, pho_tok, 256),
        "visobert": encode_texts(soc_test_raw, viso_tok, 256),
        "xlmr": encode_texts(soc_test_raw, xlmr_tok, 256),
    }

    # Check PhoBERT 256-token effective input collisions between P25 Social TRAIN / Work TRAIN and both TEST splits
    p25_tr_pt = torch.load(ROOT / "data/processed/matched_pac_v1/train.pt", map_location="cpu", weights_only=True)["input_ids"]
    wrk_tr_pt = torch.load(ROOT / "data/processed/review_extension_v1/phobert/train.pt", map_location="cpu", weights_only=True)["input_ids"]
    def tok_set(tensor_2d):
        return {tuple(x for x in row.tolist() if x != pho_tok.pad_token_id) for row in tensor_2d}
    s_tr_toks, w_tr_toks = tok_set(p25_tr_pt), tok_set(wrk_tr_pt)
    s_te_toks_list = [tuple(x for x in row.tolist() if x != pho_tok.pad_token_id) for row in ds_soc["phobert"].input_ids]
    w_te_toks_list = [tuple(x for x in row.tolist() if x != pho_tok.pad_token_id) for row in ds_work["phobert"].input_ids]
    token_collision_audit = {
        "p25_social_train_vs_social_test_6680": sum(t in s_tr_toks for t in s_te_toks_list),
        "p25_social_train_vs_social_test_5702": sum(t in s_tr_toks for t, m in zip(s_te_toks_list, soc_test_noov_mask) if m),
        "p25_social_train_vs_work_test_2122": sum(t in s_tr_toks for t in w_te_toks_list),
        "work_train_vs_work_test_2122": sum(t in w_tr_toks for t in w_te_toks_list),
        "work_train_vs_social_test_6680": sum(t in w_tr_toks for t in s_te_toks_list),
    }
    print("  256-token collision audit:", token_collision_audit, flush=True)

    # 3. Single locked forward pass over all 35 frozen checkpoints (20 Work + 15 Social)
    print("=== 3. Running locked forward inference on all 35 frozen checkpoints ===", flush=True)
    ckpt_manifest = {}
    probs_work_test: dict[str, dict[int, np.ndarray]] = defaultdict(dict)   # key = f"{src}_{arm}"
    probs_soc_test: dict[str, dict[int, np.ndarray]] = defaultdict(dict)

    run_specs = []
    # 20 Work checkpoints
    for arm in ("phobert_pac", "phobert_linear", "visobert_linear", "xlmr_large_linear"):
        for s in SEEDS:
            folder = ext.run_folder(ext_c, arm, s) if (arm, s) in ext.PLAN else p16.run_folder(old_c, arm, s)
            run_specs.append(("work", arm, s, selected(folder)))
    # 15 Social checkpoints
    for arm in ("phobert_pac", "phobert_linear", "visobert_linear"):
        for s in SEEDS:
            if arm == "phobert_pac":
                ckpt = selected(matched_run_folder(m_c, PAC, s))
            else:
                rdir = WAVE3_DIR / f"social_{arm}_seed{s}"
                res = read_json(rdir / "result.json")
                ckpt = rdir / f"selected_epoch{res['best_epoch']}.pt"
            run_specs.append(("social", arm, s, ckpt))

    for src, arm, s, ckpt_path in run_specs:
        key = f"{src}_{arm}"
        ckpt_manifest[f"{key}_seed{s}"] = {"path": str(ckpt_path.relative_to(ROOT)), "sha256": sha256(ckpt_path)}
        w_cache = PROB_CACHE / f"{key}_seed{s}_on_work_test.npy"
        s_cache = PROB_CACHE / f"{key}_seed{s}_on_social_test.npy"
        if w_cache.exists() and s_cache.exists():
            probs_work_test[key][s] = np.load(w_cache)
            probs_soc_test[key][s] = np.load(s_cache)
            continue

        cfg = ext.resolved(ext_c, arm)
        fam = ext.FAMILIES[arm]
        bs = 16 if arm == "xlmr_large_linear" else 48
        configure_runtime(s)
        model = build_model(cfg, "phobert_linear" if arm == ext.VISO else arm, s)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model.to(device).eval()

        pw = infer_probs(model, ds_work[fam], cfg, device, batch_size=bs)
        ps = infer_probs(model, ds_soc[fam], cfg, device, batch_size=bs)
        np.save(w_cache, pw.astype(np.float64))
        np.save(s_cache, ps.astype(np.float64))
        probs_work_test[key][s] = pw
        probs_soc_test[key][s] = ps
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Scored {key:24s} seed={s} on Work TEST (2,122) & Social TEST (6,680)", flush=True)

    # 4. Fit ALL calibration temperatures T and routing cutoffs tau STRICTLY on SOURCE DEV (0% TEST fitting!)
    print("=== 4. Fitting source-DEV-only temperatures T & routing cutoffs tau ===", flush=True)
    work_dev_bundle = read_json(ROOT / ext_c["data_dir"] / "phobert/bundle.json")
    work_dev_cohort = sorted(work_dev_bundle["splits"]["dev"]["rows"], key=lambda r: r["row_id"])
    work_dev_gold = np.array([int(r["main_label"]) for r in work_dev_cohort], dtype=int)

    soc_dev_bundle = read_json(ROOT / "data/processed/matched_pac_v1/bundle.json")
    soc_dev_cohort = sorted(soc_dev_bundle["splits"]["dev"]["rows"], key=lambda r: r["row_id"])
    soc_dev_gold = np.array([int(r["main_label"]) for r in soc_dev_cohort], dtype=int)

    work_dev_probs: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    soc_dev_probs: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    work_dev_T: dict[str, dict[int, float]] = defaultdict(dict)
    work_dev_tau: dict[str, dict[int, float]] = defaultdict(dict)

    for s in SEEDS:
        for arm in ("phobert_pac", "phobert_linear", "visobert_linear", "xlmr_large_linear"):
            folder = ext.run_folder(ext_c, arm, s) if (arm, s) in ext.PLAN else p16.run_folder(old_c, arm, s)
            rows = sorted(load_jsonl(folder / "dev_predictions.jsonl"), key=lambda r: r["row_id"])
            p = np.asarray([r["probabilities"] for r in rows], dtype=np.float64)
            work_dev_probs[arm][s] = p
            work_dev_T[arm][s] = float(fit_temperature_nll(p, work_dev_gold))
        for gate in ("phobert_linear", "phobert_pac"):
            ent = shannon_entropy(work_dev_probs[gate][s])
            for q in (10, 20, 30):
                work_dev_tau[f"{gate}_{q}"][s] = float(np.quantile(ent, 1.0 - q / 100.0))

        # Native Social DEV PAC probs (for CT-04 source calibration)
        srows = sorted(load_jsonl(matched_run_folder(m_c, PAC, s) / "dev_predictions.jsonl"), key=lambda r: r["row_id"])
        soc_dev_probs["phobert_pac"][s] = np.asarray([r["probabilities"] for r in srows], dtype=np.float64)

    # 5. TABLE A: In-Domain Workplace Benchmark + Calibrated Routing on ViCorpReviews TEST (2,122, 5 seeds)
    print("=== 5. Computing Table A: Work TEST (2,122) 5-seed + 3-seed P20 parity check ===", flush=True)
    work_test_arms: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    work_test_rates: dict[str, list[float]] = defaultdict(list)

    for s in SEEDS:
        c_lin = temp_scale(probs_work_test["work_phobert_linear"][s], work_dev_T["phobert_linear"][s])
        c_pac = temp_scale(probs_work_test["work_phobert_pac"][s], work_dev_T["phobert_pac"][s])
        c_vis = temp_scale(probs_work_test["work_visobert_linear"][s], work_dev_T["visobert_linear"][s])
        c_xlm = temp_scale(probs_work_test["work_xlmr_large_linear"][s], work_dev_T["xlmr_large_linear"][s])

        work_test_arms["phobert_linear"][s] = c_lin; work_test_rates["phobert_linear"].append(0.0)
        work_test_arms["phobert_pac"][s] = c_pac; work_test_rates["phobert_pac"].append(0.0)
        work_test_arms["visobert_linear"][s] = c_vis; work_test_rates["visobert_linear"].append(0.0)
        work_test_arms["xlmr_large_linear"][s] = c_xlm; work_test_rates["xlmr_large_linear"].append(1.0)

        p1, p2 = probs_work_test["work_phobert_linear"][s], probs_work_test["work_xlmr_large_linear"][s]
        t1, t2 = work_dev_T["phobert_linear"][s], work_dev_T["xlmr_large_linear"][s]
        for q, mode, name in (
            (20, "replace_allcal", "linear_20_hard"),
            (10, "soft_allcal", "linear_10_soft"),
            (20, "soft_allcal", "linear_20_soft"),
            (30, "soft_allcal", "linear_30_soft"),
        ):
            arr, rate = apply_controlled_online_cascade(p1, p2, "entropy", work_dev_tau[f"phobert_linear_{q}"][s], mode, t1, t2)
            work_test_arms[name][s] = arr
            work_test_rates[name].append(float(rate))

        arr_ps, rate_ps = apply_controlled_online_cascade(
            probs_work_test["work_phobert_pac"][s], p2, "entropy",
            work_dev_tau["phobert_pac_20"][s], "soft_allcal", work_dev_T["phobert_pac"][s], t2
        )
        work_test_arms["pac_20_soft"][s] = arr_ps
        work_test_rates["pac_20_soft"].append(float(rate_ps))
        work_test_arms["full_fusion"][s] = 0.5 * (c_lin + c_xlm)
        work_test_rates["full_fusion"].append(1.0)

    # Hard 3-seed regression parity check vs Table 9 (P20: PAC=0.7692, Linear=0.7614, XLM-R=0.7773, Soft20=0.7766)
    s3 = [42, 2024, 3407]
    p20_check = {}
    for name, expected in (("phobert_linear", 0.7614), ("phobert_pac", 0.7692), ("xlmr_large_linear", 0.7773), ("linear_20_soft", 0.7766)):
        got = round(statistics.mean(extended_metrics(work_test_gold, work_test_arms[name][s])["macro_f1"] for s in s3), 4)
        p20_check[name] = {"expected_P20_3seed": expected, "reproduced_3seed": got, "abs_diff": round(abs(got - expected), 4)}
        assert abs(got - expected) <= 0.0005, f"3-seed P20 parity check failed for {name}: got {got} vs {expected}"
    print("  [OK] Historical 3-seed P20 parity check PASSED:", p20_check, flush=True)

    tableA_rows = []
    for name in ("phobert_linear", "phobert_pac", "visobert_linear", "xlmr_large_linear", "linear_20_hard", "linear_10_soft", "linear_20_soft", "linear_30_soft", "pac_20_soft", "full_fusion"):
        ms = [full_metrics(work_test_gold, work_test_arms[name][s]) for s in SEEDS]
        tableA_rows.append({
            "system": name,
            "calls_pct": round(100.0 * statistics.mean(work_test_rates[name]), 2),
            "macro_f1_mean": round(statistics.mean(m["macro_f1"] for m in ms), 4),
            "macro_f1_sd": round(statistics.stdev(m["macro_f1"] for m in ms), 4),
            "binary_f1_mean": round(statistics.mean(m["binary_macro_f1"] for m in ms), 4),
            "off_f1_mean": round(statistics.mean(m["off_f1"] for m in ms), 4),
            "clean_fpr_pct": round(100.0 * statistics.mean(m["clean_fpr"] for m in ms), 2),
            "ece15_mean": round(statistics.mean(m["ece_15_bins"] for m in ms), 4),
            "ece15_sd": round(statistics.stdev(m["ece_15_bins"] for m in ms), 4),
            "brier_mean": round(statistics.mean(m["brier"] for m in ms), 4),
            "brier_sd": round(statistics.stdev(m["brier"] for m in ms), 4),
            "nll_mean": round(statistics.mean(m["nll"] for m in ms), 4),
            "nll_sd": round(statistics.stdev(m["nll"] for m in ms), 4),
        })
    write_csv(OUT_DIR / "tableA_work_test_5seed_benchmark.csv", tableA_rows, list(tableA_rows[0].keys()))

    print("  Running 5,000 paired cluster bootstrap CIs on Work TEST (2,122, 5 seeds)...", flush=True)
    work_test_contrasts = {}
    for cname, a_name, b_name in (
        ("linear_20_soft_minus_hard", "linear_20_soft", "linear_20_hard"),
        ("linear_20_soft_minus_pac", "linear_20_soft", "phobert_pac"),
        ("linear_20_soft_minus_linear", "linear_20_soft", "phobert_linear"),
        ("linear_20_soft_minus_xlmr", "linear_20_soft", "xlmr_large_linear"),
        ("pac_20_soft_minus_pac", "pac_20_soft", "phobert_pac"),
    ):
        work_test_contrasts[cname] = paired_cluster_bootstrap(
            work_test_gold, work_test_groups, work_test_arms[a_name], work_test_arms[b_name],
            ("macro_f1", "ece_15_bins", "brier", "nll"), B=5000
        )

    # 6. TABLE B: Complete Bidirectional Multi-Architecture Transfer on Official TEST (5 seeds)
    print("=== 6. Computing Table B: Bidirectional Transfer on Official TEST (Work 2,122 & Social 5,702 / 6,680) ===", flush=True)
    tableB_rows = []
    pac_test_cms = {}  # exact per-seed & mean CMs for Fig. 3 / Fig. 4 / Fig. 5

    for dst_label, gold_arr, mask_arr, probs_dict in (
        ("Work_TEST_2122", work_test_gold, np.ones(len(work_test_gold), dtype=bool), probs_work_test),
        ("Social_TEST_5702", soc_test_gold[soc_test_noov_mask], soc_test_noov_mask, probs_soc_test),
        ("Social_TEST_6680", soc_test_gold, np.ones(len(soc_test_gold), dtype=bool), probs_soc_test),
    ):
        for arm in ("phobert_pac", "phobert_linear", "visobert_linear", "xlmr_large_linear"):
            for src in ("work", "social"):
                key = f"{src}_{arm}"
                if key not in probs_dict:
                    continue
                ms = [full_metrics(gold_arr, probs_dict[key][s][mask_arr]) for s in SEEDS]
                if arm == "phobert_pac" and dst_label in ("Work_TEST_2122", "Social_TEST_5702"):
                    dst_short = "work" if "Work" in dst_label else "social"
                    pac_test_cms[f"{src}_to_{dst_short}"] = {
                        "support": np.bincount(gold_arr, minlength=3).tolist(),
                        "by_seed_cm": {str(s): m["cm"] for s, m in zip(SEEDS, ms)},
                        "mean_cm": np.mean([m["cm"] for m in ms], axis=0).tolist(),
                        "by_seed_metrics": {str(s): {k: v for k, v in m.items() if k != "cm"} for s, m in zip(SEEDS, ms)},
                    }
                tableB_rows.append({
                    "destination": dst_label,
                    "architecture": arm,
                    "source": src,
                    "n_rows": int(len(gold_arr)),
                    "macro_f1_mean": round(statistics.mean(m["macro_f1"] for m in ms), 4),
                    "macro_f1_sd": round(statistics.stdev(m["macro_f1"] for m in ms), 4),
                    "binary_f1_mean": round(statistics.mean(m["binary_macro_f1"] for m in ms), 4),
                    "clean_f1_mean": round(statistics.mean(m["clean_f1"] for m in ms), 4),
                    "off_f1_mean": round(statistics.mean(m["off_f1"] for m in ms), 4),
                    "hate_f1_mean": round(statistics.mean(m["hate_f1"] for m in ms), 4),
                    "clean_fpr_pct": round(100.0 * statistics.mean(m["clean_fpr"] for m in ms), 2),
                    "off_to_clean_pct": round(100.0 * statistics.mean(m["off_to_clean"] for m in ms), 2),
                    "harm_miss_pct": round(100.0 * statistics.mean(m["harm_miss"] for m in ms), 2),
                    "harm_swap_pct": round(100.0 * statistics.mean(m["harm_swap"] for m in ms), 2),
                    "F_mean": round(statistics.mean(m["F_count"] for m in ms), 1),
                    "D_mean": round(statistics.mean(m["D_count"] for m in ms), 1),
                    "S_mean": round(statistics.mean(m["S_count"] for m in ms), 1),
                })
    write_csv(OUT_DIR / "tableB_bidirectional_transfer_official_test_5seed.csv", tableB_rows, list(tableB_rows[0].keys()))

    # 7. TABLE C: Calibrated Cascade under Cross-Domain Shift on Official Social TEST (5,702 & 6,680)
    print("=== 7. Computing Table C: Calibrated Cascade under Work->Social Shift on Official TEST ===", flush=True)
    tableC_rows = []
    for dst_label, gold_arr, mask_arr in (
        ("Social_TEST_5702", soc_test_gold[soc_test_noov_mask], soc_test_noov_mask),
        ("Social_TEST_6680", soc_test_gold, np.ones(len(soc_test_gold), dtype=bool)),
    ):
        sys_ms = defaultdict(list)
        sys_tr = defaultdict(list)
        for s in SEEDS:
            p_lin = probs_soc_test["work_phobert_linear"][s][mask_arr]
            p_pac = probs_soc_test["work_phobert_pac"][s][mask_arr]
            p_xlm = probs_soc_test["work_xlmr_large_linear"][s][mask_arr]
            t_lin, t_pac, t_xlm = work_dev_T["phobert_linear"][s], work_dev_T["phobert_pac"][s], work_dev_T["xlmr_large_linear"][s]
            tau_lin, tau_pac = work_dev_tau["phobert_linear_20"][s], work_dev_tau["phobert_pac_20"][s]

            c_lin, c_pac, c_xlm = temp_scale(p_lin, t_lin), temp_scale(p_pac, t_pac), temp_scale(p_xlm, t_xlm)
            m_lin = shannon_entropy(p_lin) >= tau_lin
            m_pac = shannon_entropy(p_pac) >= tau_pac
            h20, _ = apply_controlled_online_cascade(p_lin, p_xlm, "entropy", tau_lin, "replace_allcal", t_lin, t_xlm)
            s20, _ = apply_controlled_online_cascade(p_lin, p_xlm, "entropy", tau_lin, "soft_allcal", t_lin, t_xlm)
            ps20, _ = apply_controlled_online_cascade(p_pac, p_xlm, "entropy", tau_pac, "soft_allcal", t_pac, t_xlm)
            ff = 0.5 * (c_lin + c_xlm)

            for nm, arr in (
                ("phobert_linear_cal", c_lin), ("phobert_pac_cal", c_pac), ("xlmr_large_linear_cal", c_xlm),
                ("cascade_linear_xlmr_hard20", h20), ("cascade_linear_xlmr_soft20", s20),
                ("cascade_pac_xlmr_soft20", ps20), ("full_fusion", ff),
            ):
                sys_ms[nm].append(full_metrics(gold_arr, arr))
            sys_tr["cascade_linear_xlmr_hard20"].append(transitions(gold_arr, c_lin, h20, m_lin))
            sys_tr["cascade_linear_xlmr_soft20"].append(transitions(gold_arr, c_lin, s20, m_lin))
            sys_tr["cascade_pac_xlmr_soft20"].append(transitions(gold_arr, c_pac, ps20, m_pac))

        for nm in ("phobert_linear_cal", "phobert_pac_cal", "xlmr_large_linear_cal", "cascade_linear_xlmr_hard20", "cascade_linear_xlmr_soft20", "cascade_pac_xlmr_soft20", "full_fusion"):
            ms = sys_ms[nm]
            tr = sys_tr.get(nm)
            tableC_rows.append({
                "destination": dst_label,
                "system": nm,
                "realized_xlmr_call_pct": round(100.0 * statistics.mean(x["call_rate"] for x in tr), 2) if tr else (100.0 if ("xlmr" in nm or "fusion" in nm) else 0.0),
                "macro_f1_mean": round(statistics.mean(m["macro_f1"] for m in ms), 4),
                "macro_f1_sd": round(statistics.stdev(m["macro_f1"] for m in ms), 4),
                "off_f1_mean": round(statistics.mean(m["off_f1"] for m in ms), 4),
                "clean_fpr_pct": round(100.0 * statistics.mean(m["clean_fpr"] for m in ms), 2),
                "ece15_mean": round(statistics.mean(m["ece_15_bins"] for m in ms), 4),
                "brier_mean": round(statistics.mean(m["brier"] for m in ms), 4),
                "nll_mean": round(statistics.mean(m["nll"] for m in ms), 4),
                "fixed_mean": round(statistics.mean(x["fixed"] for x in tr), 1) if tr else None,
                "harmed_mean": round(statistics.mean(x["harmed"] for x in tr), 1) if tr else None,
                "net_per_100_calls": round(statistics.mean(x["net_per_100_calls"] for x in tr), 2) if tr else None,
            })
    write_csv(OUT_DIR / "tableC_cascade_shift_official_test_5seed.csv", tableC_rows, list(tableC_rows[0].keys()))

    # 8. TABLE D: Label-Shift Controls on Official TEST (BBSE & Saerens EM fitted on unlabeled Target DEV -> evaluated on Official TEST!)
    print("=== 8. Computing Table D: Label-Shift (Oracle, BBSE, Saerens EM) on Official TEST ===", flush=True)
    pi_train = {
        "social": np.array([15105, 788, 1294], dtype=np.float64) / 17187.0,
        "work": np.array([10326, 3331, 3256], dtype=np.float64) / 16913.0,
    }
    pi_dev = {
        "social": np.bincount(soc_dev_gold, minlength=3).astype(np.float64) / len(soc_dev_gold),
        "work": np.bincount(work_dev_gold, minlength=3).astype(np.float64) / len(work_dev_gold),
    }
    tableD_rows = []
    for src, dst, tgt_gold, tgt_probs_map, dst_label in (
        ("social", "work", work_test_gold, probs_work_test["social_phobert_pac"], "Work_TEST_2122"),
        ("work", "social", soc_test_gold[soc_test_noov_mask], {s: probs_soc_test["work_phobert_pac"][s][soc_test_noov_mask] for s in SEEDS}, "Social_TEST_5702"),
    ):
        src_dev_g = soc_dev_gold if src == "social" else work_dev_gold
        src_dev_p_map = soc_dev_probs["phobert_pac"] if src == "social" else work_dev_probs["phobert_pac"]
        method_ms = defaultdict(list)
        for s in SEEDS:
            p_src_dev = src_dev_p_map[s]
            p_tgt_dev_unlab = np.asarray([r["probabilities"] for r in sorted(load_jsonl(CROSS_DEV_DIR / f"{src}_to_{dst}_seed{s}.jsonl"), key=lambda x: x["row_id"])], dtype=np.float64)
            p_tgt_test = tgt_probs_map[s]

            T_vb, b_vb = fit_vector_bias_calibration(p_src_dev, src_dev_g)
            p_src_vb = apply_vector_bias(p_src_dev, T_vb, b_vb)
            pi_s_vb = p_src_vb.mean(axis=0)
            p_tgt_dev_vb = apply_vector_bias(p_tgt_dev_unlab, T_vb, b_vb)
            p_tgt_test_vb = apply_vector_bias(p_tgt_test, T_vb, b_vb)

            # Estimate unsupervised priors strictly on UNLABELED TARGET DEV (zero TEST fitting!)
            pi_bbse = bbse_estimate(src_dev_g, p_src_dev.argmax(1), p_tgt_dev_unlab.argmax(1), pi_dev[src])
            pi_em = saerens_em(p_tgt_dev_vb, pi_s_vb)

            method_ms["1_zeroshot_unadjusted"].append(full_metrics(tgt_gold, p_tgt_test))
            method_ms["2_oracle_target_train_prior_vecbias"].append(full_metrics(tgt_gold, adjust_prior(p_tgt_test_vb, pi_s_vb, pi_train[dst])))
            method_ms["3_unsupervised_BBSE_fitDEV_evalTEST"].append(full_metrics(tgt_gold, adjust_prior(p_tgt_test_vb, pi_s_vb, pi_bbse)))
            method_ms["4_unsupervised_SaerensEM_fitDEV_evalTEST"].append(full_metrics(tgt_gold, adjust_prior(p_tgt_test_vb, pi_s_vb, pi_em)))

        for nm in ("1_zeroshot_unadjusted", "2_oracle_target_train_prior_vecbias", "3_unsupervised_BBSE_fitDEV_evalTEST", "4_unsupervised_SaerensEM_fitDEV_evalTEST"):
            ms = method_ms[nm]
            tableD_rows.append({
                "direction": f"{src}_to_{dst}", "destination": dst_label, "method": nm,
                "macro_f1_mean": round(statistics.mean(m["macro_f1"] for m in ms), 4),
                "macro_f1_sd": round(statistics.stdev(m["macro_f1"] for m in ms), 4),
                "off_f1_mean": round(statistics.mean(m["off_f1"] for m in ms), 4),
                "clean_fpr_pct": round(100.0 * statistics.mean(m["clean_fpr"] for m in ms), 2),
                "off_to_clean_pct": round(100.0 * statistics.mean(m["off_to_clean"] for m in ms), 2),
                "harm_miss_pct": round(100.0 * statistics.mean(m["harm_miss"] for m in ms), 2),
            })
    write_csv(OUT_DIR / "tableD_label_shift_official_test_5seed.csv", tableD_rows, list(tableD_rows[0].keys()))

    # Save master locked Official TEST JSON
    master_report = {
        "scope": "Locked single-pass 5-seed Official TEST evaluation (Work TEST 2,122; Social TEST No-Overlap 5,702 & Full 6,680). All T, tau, and unsupervised priors fitted strictly on DEV/TRAIN. Prior 3-seed baseline exposure disclosed transparently.",
        "elapsed_seconds": round(time.monotonic() - t_start, 1),
        "token_collision_audit": token_collision_audit,
        "p20_3seed_parity_check": p20_check,
        "checkpoint_manifest_count": len(ckpt_manifest),
        "checkpoint_manifest": ckpt_manifest,
        "tableA_work_test_benchmark": tableA_rows,
        "tableA_work_test_contrasts_boot5000": work_test_contrasts,
        "tableB_bidirectional_transfer": tableB_rows,
        "pac_official_test_confusions": pac_test_cms,
        "tableC_cascade_shift": tableC_rows,
        "tableD_label_shift": tableD_rows,
    }
    write_json(OUT_DIR / "official_test_locked_master.json", master_report)

    print("\n=== LOCKED OFFICIAL TEST PASS COMPLETE ===", flush=True)
    print("\n--- TABLE A: Work TEST (2,122, 5 seeds) ---")
    for r in tableA_rows:
        print(f"  {r['system']:18s} | Calls={r['calls_pct']:5.1f}% | F1={r['macro_f1_mean']:.4f}+/-{r['macro_f1_sd']:.4f} | OFF={r['off_f1_mean']:.4f} | ECE={r['ece15_mean']:.4f} | Brier={r['brier_mean']:.4f} | NLL={r['nll_mean']:.4f}")
    print("  Work TEST 5-seed Contrasts (5,000 bootstrap):")
    for k, v in work_test_contrasts.items():
        print(f"    {k:30s}: {v}")
    print("\n--- TABLE B: Bidirectional Transfer (Work 2,122 & Social 5,702) ---")
    for r in tableB_rows:
        if r["destination"] in ("Work_TEST_2122", "Social_TEST_5702"):
            print(f"  {r['destination']:16s} | {r['architecture']:17s} | {r['source']:6s} | F1={r['macro_f1_mean']:.4f}+/-{r['macro_f1_sd']:.4f} | OFF={r['off_f1_mean']:.4f} | FPR={r['clean_fpr_pct']:5.1f}% | O->C={r['off_to_clean_pct']:5.1f}%")
    print("\n--- TABLE C: Cascade under Work->Social Shift (Social TEST 5,702) ---")
    for r in tableC_rows:
        if r["destination"] == "Social_TEST_5702":
            print(f"  {r['system']:28s} | Calls={r['realized_xlmr_call_pct']:5.1f}% | F1={r['macro_f1_mean']:.4f} | FPR={r['clean_fpr_pct']:5.1f}% | ECE={r['ece15_mean']:.4f} | Net/100={r['net_per_100_calls']}")
    print("\n--- TABLE D: Label-Shift on Official TEST ---")
    for r in tableD_rows:
        print(f"  {r['direction']:14s} | {r['method']:40s} | F1={r['macro_f1_mean']:.4f} | OFF={r['off_f1_mean']:.4f} | FPR={r['clean_fpr_pct']:5.1f}% | O->C={r['off_to_clean_pct']:5.1f}%")


if __name__ == "__main__":
    main()
