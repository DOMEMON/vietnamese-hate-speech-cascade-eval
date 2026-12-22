"""Resumable, single-worker overnight GPU experiment & auto-plotting queue for JIIS revision.
Strictly ZERO TEST labels read or evaluated during overnight training!

Sequential Waves (auto-saves CSV/JSON + auto-renders publication plots after EACH wave):
  Wave 1 (CT-05B, G08, ~15-20 min): Few-shot PAC continued fine-tuning (n=50, 100, 500 x 2 dirs x 5 seeds = 30 runs).
                                    Auto-draws figures/fig_fewshot_curve.pdf/.png.
  Wave 2 (G04, ~1.5 hr):            Unfiltered ViHSD TRAIN (24,048) PAC (3 seeds: 42, 2024, 3407) vs Protected P25 PAC
                                    on ViTHSD DEV (1,201: 1,031 overlap vs 170 non-overlap) — DiD leakage inflation proof.
                                    Auto-draws figures/fig_g04_overlap_impact.pdf/.png.
  Wave 3 (CT-05A, G08, ~3.5-4.5 hr): Social->Work & Social->Social 5-seed training for PhoBERT-Linear (5) + ViSoBERT (5)
                                    on P25 Social TRAIN (17,187), saving per-epoch DEV probs + best-epoch cross-domain probs.
                                    Merges with Stage A (Work->Social) & PAC for complete 3-arch x 2-dir x 5-seed matrix.
                                    Auto-draws figures/fig_multibackbone_transfer.pdf/.png.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from pyvi import ViTokenizer
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src import full_data_benchmark as p16, review_extension as ext
from src.full_data_benchmark import build_model, class_weights, configure_runtime, group_counts, objective, sample_order
from src.matched_transfer import PAC, load_inputs as load_matched_inputs, master_config as matched_cfg, run_folder as matched_run_folder, selected, workplace
from src.train import autocast, evaluate
from src.train_full import atomic_save
from tools.audit_common import read_csv, read_json, text_key, write_csv, write_json

OUT_DIR = ROOT / "audits" / "jiis_revision_20261218"
EXP_DIR = ROOT / "experiments" / "jiis_revision_20261218"
FIG_DIR = OUT_DIR / "figures"
CROSS_DIR = OUT_DIR / "dev_cross_probs"
STOP_FILE = OUT_DIR / "STOP_REQUESTED"
PROGRESS_MD = OUT_DIR / "OVERNIGHT_PROGRESS.md"

SEEDS = [42, 2024, 3407, 1234, 5678]
G04_SEEDS = [42, 2024, 3407]
FEWSHOT_NS = [50, 100, 500]
TARGETS = ["individual", "groups", "religion/creed", "race/ethnicity", "politics"]
MIN_FREE_DISK_GIB = 25.0

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def log_progress(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"- `[{ts}]` {msg}"
    print(line, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with PROGRESS_MD.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def check_guards() -> None:
    if STOP_FILE.exists():
        log_progress("STOP_REQUESTED detected — halting cleanly at boundary.")
        sys.exit(0)
    free_gib = shutil.disk_usage(ROOT).free / (2**30)
    if free_gib < MIN_FREE_DISK_GIB:
        raise RuntimeError(f"Free disk {free_gib:.1f} GiB < {MIN_FREE_DISK_GIB} GiB guard; stopping cleanly.")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class DictTensorDataset(torch.utils.data.Dataset):
    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor):
        self.values = {"input_ids": input_ids, "attention_mask": attention_mask, "main_labels": labels}

    def __len__(self) -> int:
        return len(self.values["main_labels"])

    def __getitem__(self, idx: int) -> dict:
        return {k: v[idx] for k, v in self.values.items()}


def predict_probs(model: torch.nn.Module, ds: torch.utils.data.Dataset, cfg: dict, device: torch.device, batch_size: int = 32) -> np.ndarray:
    model.eval()
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    chunks = []
    with torch.no_grad():
        for cpu in loader:
            batch = {k: v.to(device) for k, v in cpu.items()}
            with autocast(cfg, device):
                logits = model(batch["input_ids"], batch["attention_mask"])["main"]
            chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def cm_metrics(gold: np.ndarray, pred: np.ndarray) -> dict:
    cm = np.zeros((3, 3), dtype=int)
    for g, p in zip(gold, pred):
        cm[g, p] += 1
    sup, prd = cm.sum(1), cm.sum(0)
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
        "off_f1": float(f1[1]),
        "hate_f1": float(f1[2]),
        "clean_fpr": float(F / max(1, sup[0])),
        "off_to_clean": float(cm[1, 0] / max(1, sup[1])),
        "harm_miss": float(D / max(1, sup[1] + sup[2])),
        "harm_swap": float(S / max(1, sup[1] + sup[2])),
        "F_count": F, "D_count": D, "S_count": S,
        "cm": cm.tolist(),
    }


def binary_f1_score(gold: np.ndarray, pred: np.ndarray) -> float:
    cm = np.zeros((2, 2), dtype=int)
    for g, p in zip(gold, pred):
        cm[g, p] += 1
    f0 = 2 * cm[0, 0] / max(1, cm[0].sum() + cm[:, 0].sum())
    f1 = 2 * cm[1, 1] / max(1, cm[1].sum() + cm[:, 1].sum())
    return float(0.5 * (f0 + f1))


# ==============================================================================
# WAVE 1: Few-shot PAC continued fine-tuning (CT-05B, G08)
# ==============================================================================
def nested_group_stratified_indices(rows: list[dict], ns: list[int], seed: int) -> dict[int, list[int]]:
    """Select nested target TRAIN subsets (n=50 subset of n=100 subset of n=500),
    at most 1 row per group_id, stratified by class with minimum floor >= 4 per class at n=50."""
    rng = np.random.default_rng(seed + 9001)
    by_class = {0: [], 1: [], 2: []}
    seen_groups = set()
    for idx, r in enumerate(rows):
        g = r["group_id"]
        if g in seen_groups:
            continue
        seen_groups.add(g)
        by_class[int(r["main_label"])].append(idx)
    for c in (0, 1, 2):
        rng.shuffle(by_class[c])
    total = sum(len(v) for v in by_class.values())
    priors = {c: len(by_class[c]) / total for c in (0, 1, 2)}

    selected_by_c = {0: [], 1: [], 2: []}
    out = {}
    for n in sorted(ns):
        # Target cumulative counts per class
        want = {c: max(4, int(round(n * priors[c]))) for c in (0, 1, 2)}
        while sum(want.values()) > n:
            mx = max((c for c in (0, 1, 2) if want[c] > 4), key=lambda c: want[c])
            want[mx] -= 1
        while sum(want.values()) < n:
            mx = max((0, 1, 2), key=lambda c: priors[c])
            want[mx] += 1
        for c in (0, 1, 2):
            need = want[c] - len(selected_by_c[c])
            if need > 0:
                start = len(selected_by_c[c])
                selected_by_c[c].extend(by_class[c][start : start + need])
        idxs = selected_by_c[0] + selected_by_c[1] + selected_by_c[2]
        assert len(idxs) == n and len(set(idxs)) == n
        out[n] = sorted(idxs)
    return out


def run_wave1_fewshot() -> None:
    log_progress("### Starting Wave 1: Few-Shot PAC Continued Fine-Tuning (n=50, 100, 500 x 2 dirs x 5 seeds)")
    m_c, ext_c = matched_cfg(), ext.master_config()
    cfg = ext.resolved(ext_c, PAC)
    social_views, social_ds = load_matched_inputs(m_c, PAC)
    work_views, work_ds = ext.load_inputs(ext_c, PAC)
    views_map = {"social": social_views, "work": work_views}
    ds_map = {"social": social_ds, "work": work_ds}
    device = torch.device("cuda")
    w1_dir = EXP_DIR / "wave1_fewshot_pac"
    w1_dir.mkdir(parents=True, exist_ok=True)

    # Load n=0 (zero-shot) and native baselines from already-verified P25 dev_analysis.json
    p25_dev = read_json(ROOT / "audits/matched_pac_v1/dev_analysis.json")["cells"]
    records = []

    for src, dst in (("social", "work"), ("work", "social")):
        dir_key = f"{src}_to_{dst}"
        tgt_dev_gold = ds_map[dst]["dev"].values["main_labels"].numpy()
        tgt_train_ds = ds_map[dst]["train"]
        tgt_train_rows = views_map[dst]["train"]

        # Record n=0 and native (full target) per seed
        for s in SEEDS:
            zs_rows = load_jsonl(CROSS_DIR / f"{dir_key}_seed{s}.jsonl")
            zs_m = cm_metrics(np.array([r["gold"] for r in zs_rows]), np.array([r["prediction"] for r in zs_rows]))
            records.append({"direction": dir_key, "n_target": 0, "seed": s, **{k: v for k, v in zs_m.items() if k != "cm"}})

            nat_cm = np.array(p25_dev[f"{dst}_to_{dst}"]["matrices"][str(s)], dtype=int)
            # Reconstruct metrics directly from nat_cm
            sup, prd = nat_cm.sum(1), nat_cm.sum(0)
            f1 = np.array([2 * nat_cm[i, i] / max(1, sup[i] + prd[i]) for i in range(3)])
            harm_tp = nat_cm[1:, 1:].sum()
            records.append({
                "direction": dir_key, "n_target": len(tgt_train_rows), "seed": s,
                "macro_f1": float(f1.mean()),
                "binary_macro_f1": float(0.5 * (f1[0] + 2 * harm_tp / max(1, sup[1:].sum() + prd[1:].sum()))),
                "clean_f1": float(f1[0]), "off_f1": float(f1[1]), "hate_f1": float(f1[2]),
                "clean_fpr": float((nat_cm[0, 1] + nat_cm[0, 2]) / sup[0]),
                "off_to_clean": float(nat_cm[1, 0] / sup[1]),
                "harm_miss": float((nat_cm[1, 0] + nat_cm[2, 0]) / (sup[1] + sup[2])),
                "harm_swap": float((nat_cm[1, 2] + nat_cm[2, 1]) / (sup[1] + sup[2])),
                "F_count": int(nat_cm[0, 1] + nat_cm[0, 2]),
                "D_count": int(nat_cm[1, 0] + nat_cm[2, 0]),
                "S_count": int(nat_cm[1, 2] + nat_cm[2, 1]),
            })

        for s in SEEDS:
            nested = nested_group_stratified_indices(tgt_train_rows, FEWSHOT_NS, seed=s)
            src_folder = matched_run_folder(m_c, PAC, s) if src == "social" else workplace(s)
            src_ckpt = selected(src_folder)

            for n in FEWSHOT_NS:
                run_path = w1_dir / f"{dir_key}_n{n}_seed{s}.json"
                if run_path.exists():
                    saved = read_json(run_path)
                    records.append({"direction": dir_key, "n_target": n, "seed": s, **{k: v for k, v in saved["metrics"].items() if k != "cm"}})
                    continue

                check_guards()
                t0 = time.monotonic()
                configure_runtime(s + n)
                model = build_model(cfg, PAC, s).to(device)
                model.load_state_dict(torch.load(src_ckpt, map_location="cpu", weights_only=True))

                idxs = torch.tensor(nested[n], dtype=torch.long)
                sub_ds = DictTensorDataset(
                    tgt_train_ds.values["input_ids"][idxs],
                    tgt_train_ds.values["attention_mask"][idxs],
                    tgt_train_ds.values["main_labels"][idxs],
                )
                # Fixed 3-epoch continued fine-tuning (NO target DEV epoch-peeking!)
                epochs = 3
                bs = 8
                accum = 2  # eff batch 16
                enc_params = list(model.encoder.parameters())
                enc_ids = {id(p) for p in enc_params}
                opt = torch.optim.AdamW([
                    {"params": enc_params, "lr": 1e-5},
                    {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": 2e-4},
                ], weight_decay=0.01, foreach=False)
                n_batches = math.ceil(len(sub_ds) / bs)
                total_upd = max(1, math.ceil(n_batches / accum) * epochs)
                sched = get_linear_schedule_with_warmup(opt, max(1, int(0.1 * total_upd)), total_upd)

                model.train()
                for ep in range(1, epochs + 1):
                    order = sample_order(len(sub_ds), s + n, ep)
                    opt.zero_grad(set_to_none=True)
                    for bi in range(n_batches):
                        sl = order[bi * bs : (bi + 1) * bs]
                        batch = {k: v[sl].to(device) for k, v in sub_ds.values.items()}
                        gw, gc_n = group_counts(sub_ds.values["main_labels"], order, bi, bs, accum, None)
                        with autocast(cfg, device):
                            out1 = model(batch["input_ids"], batch["attention_mask"])
                            out2 = model(batch["input_ids"], batch["attention_mask"])
                            loss = objective(out1, out2, batch["main_labels"], None, gw, gc_n, alpha=0.5)
                        loss.backward()
                        if (bi + 1) % accum == 0 or (bi + 1) == n_batches:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                            sched.step()
                            opt.zero_grad(set_to_none=True)

                probs = predict_probs(model, ds_map[dst]["dev"], cfg, device, batch_size=32)
                m = cm_metrics(tgt_dev_gold, probs.argmax(1))
                elapsed = round(time.monotonic() - t0, 1)
                class_cnt = Counter(sub_ds.values["main_labels"].tolist())
                write_json(run_path, {
                    "direction": dir_key, "n_target": n, "seed": s, "epochs_fixed": epochs,
                    "sampled_class_counts": {str(k): int(v) for k, v in sorted(class_cnt.items())},
                    "elapsed_seconds": elapsed, "test_loaded": False, "metrics": m,
                })
                records.append({"direction": dir_key, "n_target": n, "seed": s, **{k: v for k, v in m.items() if k != "cm"}})
                del model, opt, sched
                gc.collect()
                torch.cuda.empty_cache()
                print(f"  [Wave1] {dir_key} n={n:3d} seed={s}: F1={m['macro_f1']:.4f}, OFF={m['off_f1']:.4f}, FPR={100*m['clean_fpr']:.1f}%, O->C={100*m['off_to_clean']:.1f}% ({elapsed}s)", flush=True)

    # Aggregate & save CSV + JSON
    summary_rows = []
    for dir_key in ("social_to_work", "work_to_social"):
        ns_all = sorted({r["n_target"] for r in records if r["direction"] == dir_key})
        for n in ns_all:
            sub = [r for r in records if r["direction"] == dir_key and r["n_target"] == n]
            row = {"direction": dir_key, "n_target": n, "n_seeds": len(sub)}
            for k in ("macro_f1", "binary_macro_f1", "off_f1", "clean_fpr", "off_to_clean", "harm_miss", "harm_swap"):
                vals = [x[k] for x in sub]
                row[f"{k}_mean"] = round(statistics.mean(vals), 4)
                row[f"{k}_sd"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
            summary_rows.append(row)
    write_csv(OUT_DIR / "ct05b_fewshot_curve.csv", summary_rows, list(summary_rows[0].keys()))
    write_json(OUT_DIR / "ct05b_fewshot_curve.json", {"summary": summary_rows, "by_seed": records, "test_loaded": False})
    plot_wave1_fewshot(summary_rows)
    log_progress("Wave 1 COMPLETE: saved ct05b_fewshot_curve.csv/.json and auto-rendered figures/fig_fewshot_curve.pdf/.png.")


def plot_wave1_fewshot(summary_rows: list[dict]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), gridspec_kw={"wspace": 0.28})
    configs = [
        ("social_to_work", "(a) Social → Workplace (ViCorpReviews DEV)", "off_to_clean", "OFF → CLEAN miss (%)", "#C0392B"),
        ("work_to_social", "(b) Workplace → Social (ViHSD DEV)", "clean_fpr", "CLEAN false-alarm rate (%)", "#D35400"),
    ]
    for ax, (dir_key, title, err_key, err_lbl, err_col) in zip(axes, configs):
        rows = sorted([r for r in summary_rows if r["direction"] == dir_key], key=lambda x: x["n_target"])
        xs = np.arange(len(rows))
        xlbls = [str(r["n_target"]) if r["n_target"] < 1000 else f"Full\n({r['n_target']:,})" for r in rows]
        mf1 = [r["macro_f1_mean"] for r in rows]
        mf1_sd = [r["macro_f1_sd"] for r in rows]
        off = [r["off_f1_mean"] for r in rows]
        off_sd = [r["off_f1_sd"] for r in rows]
        err = [100.0 * r[f"{err_key}_mean"] for r in rows]
        err_sd = [100.0 * r[f"{err_key}_sd"] for r in rows]

        l1 = ax.errorbar(xs, mf1, yerr=mf1_sd, marker="o", lw=2.0, capsize=3, color="#1B4F72", label="Macro-F1")
        l2 = ax.errorbar(xs, off, yerr=off_sd, marker="s", lw=1.8, linestyle="--", capsize=3, color="#117864", label="OFFENSIVE F1")
        ax.set_xticks(xs)
        ax.set_xticklabels(xlbls)
        ax.set_xlabel("Target-domain labeled examples (n)")
        ax.set_ylabel("F1 score (5-seed mean ± SD)", color="#1B4F72")
        ax.set_ylim(0.0, 0.90)
        ax.grid(axis="y", alpha=0.3)

        ax_r = ax.twinx()
        l3 = ax_r.errorbar(xs, err, yerr=err_sd, marker="^", lw=1.8, linestyle=":", capsize=3, color=err_col, label=err_lbl)
        ax_r.set_ylabel(err_lbl, color=err_col)
        ax_r.set_ylim(0, 95)

        ax.set_title(title, fontsize=9.0, fontweight="normal", pad=8)
        lines = [l1, l2, l3]
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="center right", fontsize=7.5, framealpha=0.92)

    fig.savefig(FIG_DIR / "fig_fewshot_curve.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig_fewshot_curve.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ==============================================================================
# WAVE 2: G04 Quantitative Overlap Impact (Unfiltered ViHSD 24,048 vs Protected P25 on ViTHSD DEV 1,201)
# ==============================================================================
def build_unfiltered_vihsd_and_vithsd_dev(cfg: dict) -> tuple[DictTensorDataset, DictTensorDataset, list[dict]]:
    cache_dir = EXP_DIR / "wave2_g04_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_pt, dev_pt, vt_pt, vt_meta_p = cache_dir / "raw_train.pt", cache_dir / "raw_dev.pt", cache_dir / "vithsd_dev.pt", cache_dir / "vithsd_dev_meta.json"
    if all(p.exists() for p in (tr_pt, dev_pt, vt_pt, vt_meta_p)):
        tr_d = torch.load(tr_pt, map_location="cpu", weights_only=True)
        dv_d = torch.load(dev_pt, map_location="cpu", weights_only=True)
        vt_d = torch.load(vt_pt, map_location="cpu", weights_only=True)
        return (
            DictTensorDataset(tr_d["input_ids"], tr_d["attention_mask"], tr_d["main_labels"]),
            DictTensorDataset(dv_d["input_ids"], dv_d["attention_mask"], dv_d["main_labels"]),
            DictTensorDataset(vt_d["input_ids"], vt_d["attention_mask"], vt_d["main_labels"]),
            read_json(vt_meta_p),
        )

    tok = AutoTokenizer.from_pretrained(cfg["model_name"], revision=cfg["model_revision"], local_files_only=True)

    def encode_rows(texts: list[str], labels: list[int]) -> dict:
        seg = [ViTokenizer.tokenize(t or "") for t in texts]
        enc = tok(seg, padding="max_length", truncation=True, max_length=256, return_tensors="pt")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "main_labels": torch.tensor(labels, dtype=torch.long)}

    _, tr_rows = read_csv(ROOT / "data/source_snapshots/vihsd_legacy/train_preprocessed.csv")
    _, dv_rows = read_csv(ROOT / "data/source_snapshots/vihsd_legacy/dev_preprocessed.csv")
    _, vt_rows = read_csv(ROOT / "data/raw/vithsd/dev.xlsx.csv")

    raw_train_keys = {text_key(r["free_text"], "nfc_lower") for r in tr_rows if text_key(r["free_text"], "nfc_lower")}
    print("  [Wave2] Tokenizing raw ViHSD TRAIN (24,048), ViHSD DEV (2,672), ViTHSD DEV (1,201)...", flush=True)
    tr_d = encode_rows([r["free_text"] for r in tr_rows], [int(r["label_id"]) for r in tr_rows])
    dv_d = encode_rows([r["free_text"] for r in dv_rows], [int(r["label_id"]) for r in dv_rows])

    vt_meta = []
    vt_labels_3 = []
    for idx, r in enumerate(vt_rows):
        k = text_key(r["content"], "nfc_lower")
        tvec = [int(r[t]) for t in TARGETS]
        mx = max(tvec)
        in_raw_train = bool(k) and (k in raw_train_keys)
        vt_labels_3.append(max(0, mx - 1))  # placeholder for tensor; real eval filters mx > 0!
        vt_meta.append({
            "idx": idx, "key_nonempty": bool(k), "in_raw_vihsd_train": in_raw_train,
            "max_target": mx, "bin_label": (1 if mx >= 2 else 0) if mx > 0 else -1,
            "three_label": (mx - 1) if mx > 0 else -1,
        })
    vt_d = encode_rows([r["content"] for r in vt_rows], vt_labels_3)

    torch.save(tr_d, tr_pt)
    torch.save(dv_d, dev_pt)
    torch.save(vt_d, vt_pt)
    write_json(vt_meta_p, vt_meta)
    return (
        DictTensorDataset(tr_d["input_ids"], tr_d["attention_mask"], tr_d["main_labels"]),
        DictTensorDataset(dv_d["input_ids"], dv_d["attention_mask"], dv_d["main_labels"]),
        DictTensorDataset(vt_d["input_ids"], vt_d["attention_mask"], vt_d["main_labels"]),
        vt_meta,
    )


def train_full_5epoch(
    model: torch.nn.Module,
    train_ds: DictTensorDataset,
    dev_ds: DictTensorDataset,
    cfg: dict,
    seed: int,
    device: torch.device,
    out_folder: Path,
    batch_size: int = 8,
    grad_accum: int = 2,
    save_all_epoch_dev_probs: bool = False,
) -> tuple[Path, dict]:
    """Exact P21/P25 5-epoch training recipe (effective batch 16, CB-DRW ep 4-5, R-Drop 1.0, AdamW 2e-5/5e-4)."""
    out_folder.mkdir(parents=True, exist_ok=True)
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    optimizer = torch.optim.AdamW([
        {"params": enc_params, "lr": cfg["encoder_lr"]},
        {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": cfg["head_lr"]},
    ], weight_decay=cfg["weight_decay"], foreach=False)
    n_batches = math.ceil(len(train_ds) / batch_size)
    updates_per_epoch = math.ceil(n_batches / grad_accum)
    total_updates = updates_per_epoch * 5
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_updates * cfg["warmup_ratio"]), total_updates)
    counts = torch.bincount(train_ds.values["main_labels"], minlength=3).float()
    dev_gold = dev_ds.values["main_labels"].numpy()

    best_f1, best_ep = -1.0, 1
    history = []
    t0 = time.monotonic()

    for epoch in range(1, 6):
        check_guards()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = sample_order(len(train_ds), seed, epoch)
        weights = class_weights(cfg, counts, epoch, device)
        losses = []
        for bi in range(n_batches):
            sl = order[bi * batch_size : (bi + 1) * batch_size]
            batch = {k: v[sl].to(device) for k, v in train_ds.values.items()}
            gw, gc_n = group_counts(train_ds.values["main_labels"], order, bi, batch_size, grad_accum, weights)
            with autocast(cfg, device):
                first = model(batch["input_ids"], batch["attention_mask"])
                second = model(batch["input_ids"], batch["attention_mask"])
                loss = objective(first, second, batch["main_labels"], weights, gw, gc_n, cfg["rdrop_alpha"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch} batch {bi}")
            loss.backward()
            losses.append(float(loss.detach()))
            if (bi + 1) % grad_accum == 0 or (bi + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        dev_probs = predict_probs(model, dev_ds, cfg, device, batch_size=32)
        m = cm_metrics(dev_gold, dev_probs.argmax(1))
        history.append({"epoch": epoch, "mean_loss": round(float(np.mean(losses)), 5), "dev_macro_f1": round(m["macro_f1"], 5), "elapsed_sec": round(time.monotonic() - t0, 1)})
        if save_all_epoch_dev_probs:
            np.save(out_folder / f"dev_probs_epoch{epoch}.npy", dev_probs.astype(np.float32))
        if m["macro_f1"] > best_f1:
            best_f1, best_ep = m["macro_f1"], epoch
            atomic_save(model.state_dict(), out_folder / f"selected_epoch{epoch}.pt")
            for earlier in range(1, epoch):
                if earlier != best_ep:
                    (out_folder / f"selected_epoch{earlier}.pt").unlink(missing_ok=True)
        print(f"    Epoch {epoch}/5: loss={np.mean(losses):.4f}, dev_F1={m['macro_f1']:.4f} (best ep={best_ep}, {time.monotonic()-t0:.0f}s)", flush=True)

    best_path = out_folder / f"selected_epoch{best_ep}.pt"
    write_json(out_folder / "history.json", history)
    meta = {"seed": seed, "best_epoch": best_ep, "best_dev_macro_f1": round(best_f1, 5), "elapsed_seconds": round(time.monotonic() - t0, 1), "batch_size": batch_size, "grad_accum": grad_accum, "effective_batch": batch_size * grad_accum, "test_loaded": False}
    write_json(out_folder / "result.json", meta)
    return best_path, meta


def run_wave2_g04_overlap_impact() -> None:
    log_progress("### Starting Wave 2: G04 Quantitative Overlap Inflation Proof (3 seeds Unfiltered ViHSD 24,048 vs Protected P25 on ViTHSD DEV 1,201)")
    m_c, ext_c = matched_cfg(), ext.master_config()
    cfg = ext.resolved(ext_c, PAC)
    tr_ds, dv_ds, vt_ds, vt_meta = build_unfiltered_vihsd_and_vithsd_dev(cfg)
    device = torch.device("cuda")
    w2_dir = EXP_DIR / "wave2_g04_unfiltered_pac"
    w2_dir.mkdir(parents=True, exist_ok=True)

    # Train 3 seeds on Unfiltered ViHSD TRAIN (24,048) & evaluate both Unfiltered and Protected P25 on ViTHSD DEV (1,201)
    by_seed_rows = []
    for s in G04_SEEDS:
        run_dir = w2_dir / f"unfiltered_pac_seed{s}"
        if (run_dir / "result.json").exists():
            res = read_json(run_dir / "result.json")
            unfilt_ckpt = run_dir / f"selected_epoch{res['best_epoch']}.pt"
            print(f"  [Wave2] Reusing completed unfiltered PAC seed {s} (ep={res['best_epoch']})", flush=True)
        else:
            check_guards()
            log_progress(f"Training Unfiltered ViHSD-24048 PAC seed {s}...")
            configure_runtime(s)
            model = build_model(cfg, PAC, s).to(device)
            unfilt_ckpt, _ = train_full_5epoch(model, tr_ds, dv_ds, cfg, s, device, run_dir, batch_size=8, grad_accum=2)
            del model
            gc.collect()
            torch.cuda.empty_cache()

        # Score BOTH Unfiltered PAC and Protected P25 PAC on ViTHSD DEV (1,201)
        p25_ckpt = selected(matched_run_folder(m_c, PAC, s))
        for regime, ckpt_path in (("Unfiltered_ViHSD_24048", unfilt_ckpt), ("Protected_P25_17187", p25_ckpt)):
            configure_runtime(s)
            model = build_model(cfg, PAC, s).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
            probs = predict_probs(model, vt_ds, cfg, device, batch_size=32)
            preds_3 = probs.argmax(1)
            preds_bin = (preds_3 >= 1).astype(int)
            del model
            gc.collect()
            torch.cuda.empty_cache()

            # Evaluate separately on Overlap (in_raw_vihsd_train=True) vs Non-Overlap (False), restricted to target-present rows (max_target > 0)
            for grp_name, flag in (("Overlap_with_RawTRAIN", True), ("NonOverlap_Unseen", False)):
                idxs = [m["idx"] for m in vt_meta if m["max_target"] > 0 and m["in_raw_vihsd_train"] == flag]
                g3 = np.array([vt_meta[i]["three_label"] for i in idxs], dtype=int)
                gb = np.array([vt_meta[i]["bin_label"] for i in idxs], dtype=int)
                p3 = preds_3[idxs]
                pb = preds_bin[idxs]
                m3 = cm_metrics(g3, p3)
                bf1 = binary_f1_score(gb, pb)
                by_seed_rows.append({
                    "regime": regime, "subset": grp_name, "seed": s,
                    "n_target_present": len(idxs),
                    "support_C": int((g3 == 0).sum()), "support_O": int((g3 == 1).sum()), "support_H": int((g3 == 2).sum()),
                    "macro_f1_3cls": round(m3["macro_f1"], 4),
                    "binary_macro_f1": round(bf1, 4),
                    "clean_f1": round(m3["clean_f1"], 4),
                    "off_f1": round(m3["off_f1"], 4),
                    "hate_f1": round(m3["hate_f1"], 4),
                })

    # Summarize & compute Difference-in-Differences (DiD) inflation
    summary = []
    for regime in ("Unfiltered_ViHSD_24048", "Protected_P25_17187"):
        for subset in ("Overlap_with_RawTRAIN", "NonOverlap_Unseen"):
            sub = [r for r in by_seed_rows if r["regime"] == regime and r["subset"] == subset]
            summary.append({
                "regime": regime, "subset": subset, "n_target_present": sub[0]["n_target_present"],
                "macro_f1_3cls_mean": round(statistics.mean(x["macro_f1_3cls"] for x in sub), 4),
                "macro_f1_3cls_sd": round(statistics.stdev(x["macro_f1_3cls"] for x in sub), 4),
                "binary_macro_f1_mean": round(statistics.mean(x["binary_macro_f1"] for x in sub), 4),
                "binary_macro_f1_sd": round(statistics.stdev(x["binary_macro_f1"] for x in sub), 4),
            })

    # Per-seed DiD: (Unf_Over - Unf_Non) - (Prot_Over - Prot_Non)
    did_3cls, did_bin = [], []
    for s in G04_SEEDS:
        get = lambda reg, sub, k: [r[k] for r in by_seed_rows if r["regime"] == reg and r["subset"] == sub and r["seed"] == s][0]
        did_3cls.append((get("Unfiltered_ViHSD_24048", "Overlap_with_RawTRAIN", "macro_f1_3cls") - get("Unfiltered_ViHSD_24048", "NonOverlap_Unseen", "macro_f1_3cls"))
                        - (get("Protected_P25_17187", "Overlap_with_RawTRAIN", "macro_f1_3cls") - get("Protected_P25_17187", "NonOverlap_Unseen", "macro_f1_3cls")))
        did_bin.append((get("Unfiltered_ViHSD_24048", "Overlap_with_RawTRAIN", "binary_macro_f1") - get("Unfiltered_ViHSD_24048", "NonOverlap_Unseen", "binary_macro_f1"))
                       - (get("Protected_P25_17187", "Overlap_with_RawTRAIN", "binary_macro_f1") - get("Protected_P25_17187", "NonOverlap_Unseen", "binary_macro_f1")))
    did_summary = {
        "did_3cls_mean": round(statistics.mean(did_3cls), 4), "did_3cls_sd": round(statistics.stdev(did_3cls), 4),
        "did_bin_mean": round(statistics.mean(did_bin), 4), "did_bin_sd": round(statistics.stdev(did_bin), 4),
    }
    write_csv(OUT_DIR / "g04_overlap_impact.csv", summary, list(summary[0].keys()))
    write_json(OUT_DIR / "g04_overlap_impact.json", {
        "scope": "ViTHSD DEV (1,201 rows; target-present subsets ONLY; ZERO TEST labels read); 3 seeds (42, 2024, 3407).",
        "summary": summary, "did_inflation": did_summary, "by_seed": by_seed_rows,
    })
    plot_wave2_g04(summary, did_summary)
    log_progress(f"Wave 2 COMPLETE: G04 DiD inflation 3-cls={did_summary['did_3cls_mean']:+.4f}, binary={did_summary['did_bin_mean']:+.4f}; saved fig_g04_overlap_impact.pdf/.png.")


def plot_wave2_g04(summary: list[dict], did: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), gridspec_kw={"wspace": 0.28})
    regimes = ["Unfiltered_ViHSD_24048", "Protected_P25_17187"]
    reg_lbls = ["Unfiltered ViHSD TRAIN\n(85.9% overlap)", "Group-Protected P25\n(0.0% overlap)"]
    x = np.arange(2)
    w = 0.34

    for ax, (metric, title, did_val) in zip(axes, [
        ("binary_macro_f1", "(a) ViTHSD DEV binary harm Macro-F1", did["did_bin_mean"]),
        ("macro_f1_3cls", "(b) ViTHSD DEV 3-class mapped Macro-F1", did["did_3cls_mean"]),
    ]):
        ov_m = [next(r[f"{metric}_mean"] for r in summary if r["regime"] == rg and r["subset"] == "Overlap_with_RawTRAIN") for rg in regimes]
        ov_s = [next(r[f"{metric}_sd"] for r in summary if r["regime"] == rg and r["subset"] == "Overlap_with_RawTRAIN") for rg in regimes]
        no_m = [next(r[f"{metric}_mean"] for r in summary if r["regime"] == rg and r["subset"] == "NonOverlap_Unseen") for rg in regimes]
        no_s = [next(r[f"{metric}_sd"] for r in summary if r["regime"] == rg and r["subset"] == "NonOverlap_Unseen") for rg in regimes]

        b1 = ax.bar(x - w / 2, ov_m, w, yerr=ov_s, capsize=3, color="#1B4F72", label="Overlap subset (in raw TRAIN)")
        b2 = ax.bar(x + w / 2, no_m, w, yerr=no_s, capsize=3, color="#D35400", label="Non-overlap subset (unseen)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)
        ax.set_xticks(x)
        ax.set_xticklabels(reg_lbls)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Macro-F1 (3-seed mean ± SD)")
        ax.set_title(f"{title}\n(DiD inflation = {did_val:+.3f})", fontsize=8.8, fontweight="normal", pad=8)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right", fontsize=7.5)

    fig.savefig(FIG_DIR / "fig_g04_overlap_impact.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig_g04_overlap_impact.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ==============================================================================
# WAVE 3: Multi-Architecture Social->Work & Social->Social (PhoBERT-Linear + ViSoBERT x 5 seeds)
# ==============================================================================
def load_p25_social_for_visobert(ext_c: dict) -> tuple[DictTensorDataset, DictTensorDataset]:
    cache_dir = EXP_DIR / "wave3_social_visobert_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_p, dv_p = cache_dir / "train.pt", cache_dir / "dev.pt"
    if tr_p.exists() and dv_p.exists():
        tr_d = torch.load(tr_p, map_location="cpu", weights_only=True)
        dv_d = torch.load(dv_p, map_location="cpu", weights_only=True)
        return (
            DictTensorDataset(tr_d["input_ids"], tr_d["attention_mask"], tr_d["main_labels"]),
            DictTensorDataset(dv_d["input_ids"], dv_d["attention_mask"], dv_d["main_labels"]),
        )
    p25_bundle = read_json(ROOT / "data/processed/matched_pac_v1/bundle.json")
    pilot_tr = {r["row_id"]: r["text"] for r in load_jsonl(ROOT / "data/processed/pilot_v1/train.jsonl")}
    pilot_dv = {r["row_id"]: r["text"] for r in load_jsonl(ROOT / "data/processed/pilot_v1/dev.jsonl")}
    cfg = ext.resolved(ext_c, ext.VISO)
    tok = AutoTokenizer.from_pretrained(cfg["model_name"], revision=cfg["model_revision"], local_files_only=True)

    def enc_split(rows_meta: list[dict], txt_map: dict) -> dict:
        texts = [txt_map[r["row_id"]] for r in rows_meta]
        labels = [int(r["main_label"]) for r in rows_meta]
        e = tok(texts, padding="max_length", truncation=True, max_length=256, return_tensors="pt")
        return {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"], "main_labels": torch.tensor(labels, dtype=torch.long)}

    print("  [Wave3] Tokenizing P25 Social TRAIN (17,187) & DEV (2,390) for ViSoBERT...", flush=True)
    tr_d = enc_split(p25_bundle["splits"]["train"]["rows"], pilot_tr)
    dv_d = enc_split(p25_bundle["splits"]["dev"]["rows"], pilot_dv)
    torch.save(tr_d, tr_p)
    torch.save(dv_d, dv_p)
    return (
        DictTensorDataset(tr_d["input_ids"], tr_d["attention_mask"], tr_d["main_labels"]),
        DictTensorDataset(dv_d["input_ids"], dv_d["attention_mask"], dv_d["main_labels"]),
    )


def run_wave3_multibackbone_social() -> None:
    log_progress("### Starting Wave 3: Multi-Architecture Social Training (PhoBERT-Linear x 5 + ViSoBERT x 5 on P25 Social 17,187)")
    m_c, ext_c, old_c = matched_cfg(), ext.master_config(), p16.master_config()
    p25_views, p25_phobert_ds = load_matched_inputs(m_c, PAC)
    work_pho_views, work_pho_ds = ext.load_inputs(ext_c, "phobert_linear")
    work_viso_views, work_viso_ds = ext.load_inputs(ext_c, ext.VISO)
    soc_viso_tr, soc_viso_dv = load_p25_social_for_visobert(ext_c)
    device = torch.device("cuda")
    w3_dir = EXP_DIR / "wave3_social_multibackbone"
    w3_dir.mkdir(parents=True, exist_ok=True)

    arm_specs = [
        ("phobert_linear", p25_phobert_ds["train"], p25_phobert_ds["dev"], work_pho_ds["dev"], p25_views["dev"], work_pho_views["dev"]),
        ("visobert_linear", soc_viso_tr, soc_viso_dv, work_viso_ds["dev"], p25_views["dev"], work_viso_views["dev"]),
    ]

    for arm, soc_tr_ds, soc_dv_ds, wrk_dv_ds, soc_dv_rows, wrk_dv_rows in arm_specs:
        cfg = ext.resolved(ext_c, arm)
        for s in SEEDS:
            run_dir = w3_dir / f"social_{arm}_seed{s}"
            s2s_path = CROSS_DIR / f"social_to_social_{arm}_seed{s}.jsonl"
            s2w_path = CROSS_DIR / f"social_to_work_{arm}_seed{s}.jsonl"
            if (run_dir / "result.json").exists() and s2s_path.exists() and s2w_path.exists():
                print(f"  [Wave3] Skipping completed social_{arm}_seed{s}", flush=True)
                continue

            check_guards()
            if (run_dir / "result.json").exists():
                res = read_json(run_dir / "result.json")
                ckpt = run_dir / f"selected_epoch{res['best_epoch']}.pt"
            else:
                log_progress(f"Training Social {arm} seed {s}...")
                configure_runtime(s)
                model = build_model(cfg, "phobert_linear" if arm == ext.VISO else arm, s).to(device)
                ckpt, res = train_full_5epoch(model, soc_tr_ds, soc_dv_ds, cfg, s, device, run_dir, batch_size=8, grad_accum=2, save_all_epoch_dev_probs=True)
                del model
                gc.collect()
                torch.cuda.empty_cache()

            # Export exact Social->Social and Social->Work DEV predictions from selected checkpoint
            configure_runtime(s)
            model = build_model(cfg, "phobert_linear" if arm == ext.VISO else arm, s).to(device)
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            for dst_path, ds_eval, rows_meta in ((s2s_path, soc_dv_ds, soc_dv_rows), (s2w_path, wrk_dv_ds, wrk_dv_rows)):
                probs = predict_probs(model, ds_eval, cfg, device, batch_size=32)
                with dst_path.open("w", encoding="utf-8") as f:
                    for meta, pr in zip(rows_meta, probs):
                        f.write(json.dumps({
                            "row_id": meta["row_id"], "group_id": meta["group_id"],
                            "gold": int(meta["main_label"]), "prediction": int(np.argmax(pr)),
                            "probabilities": [float(x) for x in pr],
                        }) + "\n")
            del model
            gc.collect()
            torch.cuda.empty_cache()
            log_progress(f"Finished Social {arm} seed {s} (best ep={res['best_epoch']}, Social DEV F1={res['best_dev_macro_f1']:.4f}).")

    # Assemble complete 3-architecture (PAC, PhoBERT-Linear, ViSoBERT) x 4-direction x 5-seed matrix (+ XLM-R Work->Work & Work->Social)
    rows_out = []
    for arm in ("phobert_pac", "phobert_linear", "visobert_linear", "xlmr_large_linear"):
        for src, dst in (("work", "work"), ("social", "work"), ("social", "social"), ("work", "social")):
            if arm == "xlmr_large_linear" and src == "social":
                continue  # XLM-R Social is optional Wave 4
            seed_ms = []
            for s in SEEDS:
                if src == "work" and dst == "work":
                    folder = ext.run_folder(ext_c, arm, s) if (arm, s) in ext.PLAN else p16.run_folder(old_c, arm, s)
                    p = folder / "dev_predictions.jsonl"
                elif src == "social" and dst == "social":
                    p = (matched_run_folder(m_c, PAC, s) / "dev_predictions.jsonl") if arm == "phobert_pac" else (CROSS_DIR / f"social_to_social_{arm}_seed{s}.jsonl")
                elif src == "social" and dst == "work":
                    p = CROSS_DIR / (f"social_to_work_seed{s}.jsonl" if arm == "phobert_pac" else f"social_to_work_{arm}_seed{s}.jsonl")
                else:
                    p = CROSS_DIR / (f"work_to_social_seed{s}.jsonl" if arm == "phobert_pac" else f"work_to_social_{arm}_seed{s}.jsonl")
                items = load_jsonl(p)
                m = cm_metrics(np.array([r["gold"] for r in items]), np.array([r["prediction"] for r in items]))
                seed_ms.append(m)
            row = {"architecture": arm, "source": src, "destination": dst, "n_seeds": len(seed_ms)}
            for k in ("macro_f1", "binary_macro_f1", "off_f1", "clean_fpr", "off_to_clean", "harm_miss", "harm_swap"):
                vals = [x[k] for x in seed_ms]
                row[f"{k}_mean"] = round(statistics.mean(vals), 4)
                row[f"{k}_sd"] = round(statistics.stdev(vals), 4)
            rows_out.append(row)

    write_csv(OUT_DIR / "ct05a_multibackbone_2way.csv", rows_out, list(rows_out[0].keys()))
    write_json(OUT_DIR / "ct05a_multibackbone_2way.json", {"summary": rows_out, "test_loaded": False})
    plot_wave3_multibackbone(rows_out)
    log_progress("Wave 3 COMPLETE: saved ct05a_multibackbone_2way.csv/.json and auto-rendered figures/fig_multibackbone_transfer.pdf/.png.")


def plot_wave3_multibackbone(rows_out: list[dict]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"wspace": 0.28})
    archs = [("phobert_pac", "PAC\n(PhoBERT)"), ("phobert_linear", "Linear\n(PhoBERT)"), ("visobert_linear", "Linear\n(ViSoBERT)"), ("xlmr_large_linear", "Linear\n(XLM-R-L)")]

    # Panel (a): Social -> Work (Macro-F1 & OFF->CLEAN miss)
    ax = axes[0]
    a3 = archs[:3]
    x = np.arange(len(a3))
    w = 0.34
    nat = [next(r["macro_f1_mean"] for r in rows_out if r["architecture"] == a and r["source"] == "work" and r["destination"] == "work") for a, _ in a3]
    nat_s = [next(r["macro_f1_sd"] for r in rows_out if r["architecture"] == a and r["source"] == "work" and r["destination"] == "work") for a, _ in a3]
    crs = [next(r["macro_f1_mean"] for r in rows_out if r["architecture"] == a and r["source"] == "social" and r["destination"] == "work") for a, _ in a3]
    crs_s = [next(r["macro_f1_sd"] for r in rows_out if r["architecture"] == a and r["source"] == "social" and r["destination"] == "work") for a, _ in a3]
    o2c = [100 * next(r["off_to_clean_mean"] for r in rows_out if r["architecture"] == a and r["source"] == "social" and r["destination"] == "work") for a, _ in a3]

    b1 = ax.bar(x - w / 2, nat, w, yerr=nat_s, capsize=3, color="#1B4F72", label="Native Work → Work")
    b2 = ax.bar(x + w / 2, crs, w, yerr=crs_s, capsize=3, color="#C0392B", label="Transfer Social → Work")
    for xi, (bv, miss) in enumerate(zip(b2, o2c)):
        ax.text(bv.get_x() + bv.get_width() / 2, bv.get_height() + 0.025, f"{bv.get_height():.3f}\n(O→C {miss:.0f}%)", ha="center", va="bottom", fontsize=7.0, color="#922B21")
    for bv in b1:
        ax.text(bv.get_x() + bv.get_width() / 2, bv.get_height() + 0.02, f"{bv.get_height():.3f}", ha="center", va="bottom", fontsize=7.2, color="#1B4F72")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in a3])
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Macro-F1 (5-seed mean ± SD)")
    ax.set_title("(a) Destination: Workplace DEV (Social → Work)", fontsize=8.8, fontweight="normal", pad=8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.5)

    # Panel (b): Work -> Social (all 4 models!)
    ax2 = axes[1]
    x4 = np.arange(len(archs))
    nat4 = [next((r["macro_f1_mean"] for r in rows_out if r["architecture"] == a and r["source"] == "social" and r["destination"] == "social"), np.nan) for a, _ in archs]
    nat4_s = [next((r["macro_f1_sd"] for r in rows_out if r["architecture"] == a and r["source"] == "social" and r["destination"] == "social"), 0.0) for a, _ in archs]
    crs4 = [next(r["macro_f1_mean"] for r in rows_out if r["architecture"] == a and r["source"] == "work" and r["destination"] == "social") for a, _ in archs]
    crs4_s = [next(r["macro_f1_sd"] for r in rows_out if r["architecture"] == a and r["source"] == "work" and r["destination"] == "social") for a, _ in archs]
    fpr4 = [100 * next(r["clean_fpr_mean"] for r in rows_out if r["architecture"] == a and r["source"] == "work" and r["destination"] == "social") for a, _ in archs]

    for xi in range(len(archs)):
        if not np.isnan(nat4[xi]):
            b = ax2.bar(xi - w / 2, nat4[xi], w, yerr=nat4_s[xi], capsize=3, color="#117864", label="Native Social → Social" if xi == 0 else None)
            ax2.text(xi - w / 2, nat4[xi] + 0.02, f"{nat4[xi]:.3f}", ha="center", va="bottom", fontsize=7.2, color="#117864")
        pos = (xi + w / 2) if not np.isnan(nat4[xi]) else xi
        b = ax2.bar(pos, crs4[xi], w, yerr=crs4_s[xi], capsize=3, color="#D35400", label="Transfer Work → Social" if xi == 0 else None)
        ax2.text(pos, crs4[xi] + 0.025, f"{crs4[xi]:.3f}\n(FPR {fpr4[xi]:.0f}%)", ha="center", va="bottom", fontsize=7.0, color="#A04000")
    ax2.set_xticks(x4)
    ax2.set_xticklabels([lbl for _, lbl in archs])
    ax2.set_ylim(0, 0.90)
    ax2.set_ylabel("Macro-F1 (5-seed mean ± SD)")
    ax2.set_title("(b) Destination: Social DEV (Work → Social)", fontsize=8.8, fontweight="normal", pad=8)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=7.5)

    fig.savefig(FIG_DIR / "fig_multibackbone_transfer.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig_multibackbone_transfer.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--waves", nargs="+", choices=["1", "2", "3"], default=["1", "2", "3"])
    args = p.parse_args()
    log_progress(f"=== Overnight GPU Queue Started (waves={args.waves}, GPU={torch.cuda.get_device_name(0)}, free_disk={shutil.disk_usage(ROOT).free/2**30:.1f} GiB) ===")
    if "1" in args.waves:
        run_wave1_fewshot()
    if "2" in args.waves:
        run_wave2_g04_overlap_impact()
    if "3" in args.waves:
        run_wave3_multibackbone_social()
    log_progress("=== ALL REQUESTED OVERNIGHT WAVES FINISHED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
