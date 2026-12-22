"""Stage A (0 hours of training, ZERO TEST labels touched):
Forward-only inference of all 15 frozen Work checkpoints (PhoBERT-Linear, ViSoBERT, XLM-R-large x 5 seeds)
on ViHSD Social DEV (2,390 rows), plus paired Work->Social 4-architecture transfer (G08)
and Work->Social calibrated 2-stage cascade evaluation CT-05C (G03).
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src import full_data_benchmark as p16, review_extension as ext
from src.matched_transfer import PAC, load_inputs as load_matched_inputs, master_config as matched_cfg, selected
from src.train import autocast
from tools.audit_common import read_json, write_csv, write_json
from tools.evaluate_calibration_controlled_cascade_v3_20261123 import (
    apply_controlled_online_cascade, extended_metrics, fit_temperature_nll, shannon_entropy, temp_scale,
)

OUT_DIR = ROOT / "audits" / "jiis_revision_20261218"
CROSS_DIR = OUT_DIR / "dev_cross_probs"
SEEDS = [42, 2024, 3407, 1234, 5678]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class SimpleTensorDataset(torch.utils.data.Dataset):
    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "main_labels": self.labels[idx],
        }


def encode_social_dev_for_family(family: str, social_rows: list[dict], ext_c: dict) -> SimpleTensorDataset:
    if family == "phobert":
        # Reuse exact verified P25 tensor
        _, ds = load_matched_inputs(matched_cfg(), PAC)
        return ds["dev"]
    elif family == "visobert":
        cfg = ext.resolved(ext_c, ext.VISO)
        tok = AutoTokenizer.from_pretrained(cfg["model_name"], revision=cfg["model_revision"], local_files_only=True)
        texts = [r["text"] for r in social_rows]
    elif family == "xlmr":
        cfg = ext.resolved(ext_c, "xlmr_large_linear")
        tok = AutoTokenizer.from_pretrained(cfg["model_name"], revision=cfg["model_revision"], local_files_only=True)
        texts = [r["text"] for r in social_rows]
    else:
        raise ValueError(f"Unknown family: {family}")

    enc = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    labels = torch.tensor([int(r["main_label"]) for r in social_rows], dtype=torch.long)
    return SimpleTensorDataset(enc["input_ids"], enc["attention_mask"], labels)


def eval_transfer_metrics(gold: np.ndarray, probs: np.ndarray) -> dict:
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
        "harm_miss": float(D / max(1, sup[1] + sup[2])),
        "harm_swap": float(S / max(1, sup[1] + sup[2])),
        "F_count": F,
        "D_count": D,
        "S_count": S,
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CROSS_DIR.mkdir(parents=True, exist_ok=True)
    old_c, ext_c = p16.master_config(), ext.master_config()

    # Load exact P25 Social DEV row order (matching matched_pac_v1 bundle)
    social_bundle = read_json(ROOT / "data/processed/matched_pac_v1/bundle.json")
    pilot_dev_text = {r["row_id"]: r["text"] for r in load_jsonl(ROOT / "data/processed/pilot_v1/dev.jsonl")}
    social_rows = []
    for r in social_bundle["splits"]["dev"]["rows"]:
        social_rows.append({
            "row_id": r["row_id"],
            "group_id": r["group_id"],
            "main_label": int(r["main_label"]),
            "text": pilot_dev_text[r["row_id"]],
        })
    assert len(social_rows) == 2390

    # Prepare datasets per family
    datasets = {}
    for fam in ("phobert", "visobert", "xlmr"):
        datasets[fam] = encode_social_dev_for_family(fam, social_rows, ext_c)
        print(f"Encoded Social DEV (2,390) for family={fam}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms_to_run = ["phobert_linear", "visobert_linear", "xlmr_large_linear"]

    for arm in arms_to_run:
        fam = ext.FAMILIES[arm]
        cfg = ext.resolved(ext_c, arm)
        bs = 16 if arm == "xlmr_large_linear" else 32
        loader = torch.utils.data.DataLoader(datasets[fam], batch_size=bs, shuffle=False)
        for s in SEEDS:
            out_path = CROSS_DIR / f"work_to_social_{arm}_seed{s}.jsonl"
            if out_path.exists():
                continue
            folder = ext.run_folder(ext_c, arm, s) if (arm, s) in ext.PLAN else p16.run_folder(old_c, arm, s)
            p16.configure_runtime(s)
            model = p16.build_model(cfg, "phobert_linear" if arm == ext.VISO else arm, s)
            model.load_state_dict(torch.load(selected(folder), map_location="cpu", weights_only=True))
            model.to(device).eval()
            all_probs = []
            with torch.no_grad():
                for cpu in loader:
                    batch = {k: v.to(device) for k, v in cpu.items()}
                    with autocast(cfg, device):
                        logits = model(batch["input_ids"], batch["attention_mask"])["main"]
                    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                    all_probs.append(probs)
            probs_arr = np.concatenate(all_probs, axis=0)
            assert len(probs_arr) == len(social_rows)
            with out_path.open("w", encoding="utf-8") as f:
                for meta, pr in zip(social_rows, probs_arr):
                    f.write(json.dumps({
                        "row_id": meta["row_id"],
                        "group_id": meta["group_id"],
                        "gold": meta["main_label"],
                        "prediction": int(np.argmax(pr)),
                        "probabilities": [float(x) for x in pr],
                    }) + "\n")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"  Exported {out_path.name}", flush=True)

    # Load Work DEV predictions (for source-only T1, T2, tau_20 fitting) & Social DEV predictions (all 4 Work models)
    work_bundle = read_json(ROOT / ext_c["data_dir"] / "phobert/bundle.json")
    work_cohort = sorted(work_bundle["splits"]["dev"]["rows"], key=lambda r: r["row_id"])
    work_gold = np.array([int(r["main_label"]) for r in work_cohort], dtype=int)

    social_sorted_ids = sorted(r["row_id"] for r in social_rows)
    social_gold_map = {r["row_id"]: r["main_label"] for r in social_rows}
    social_gold = np.array([social_gold_map[rid] for rid in social_sorted_ids], dtype=int)

    all_arms = ["phobert_pac", "phobert_linear", "visobert_linear", "xlmr_large_linear"]
    systems = [
        "phobert_pac_raw",
        "phobert_linear_raw",
        "visobert_linear_raw",
        "xlmr_large_linear_raw",
        "phobert_pac_cal",
        "phobert_linear_cal",
        "xlmr_large_linear_cal",
        "cascade_linear_xlmr_hard20",
        "cascade_linear_xlmr_soft20",
        "cascade_pac_xlmr_soft20",
        "full_fusion_linear_xlmr",
    ]
    by_seed = {sys_name: [] for sys_name in systems}
    trans_by_seed = {k: [] for k in ("cascade_linear_xlmr_hard20", "cascade_linear_xlmr_soft20", "cascade_pac_xlmr_soft20")}
    src_params = {}

    for s in SEEDS:
        work_p = {}
        soc_p = {}
        for arm in all_arms:
            folder = ext.run_folder(ext_c, arm, s) if (arm, s) in ext.PLAN else p16.run_folder(old_c, arm, s)
            w_rows = sorted(load_jsonl(folder / "dev_predictions.jsonl"), key=lambda r: r["row_id"])
            work_p[arm] = np.asarray([r["probabilities"] for r in w_rows], dtype=np.float64)

            c_path = CROSS_DIR / (f"work_to_social_seed{s}.jsonl" if arm == "phobert_pac" else f"work_to_social_{arm}_seed{s}.jsonl")
            s_rows = sorted(load_jsonl(c_path), key=lambda r: r["row_id"])
            assert [r["row_id"] for r in s_rows] == social_sorted_ids
            soc_p[arm] = np.asarray([r["probabilities"] for r in s_rows], dtype=np.float64)

        # Fit temperatures & entropy thresholds STRICTLY on source Work DEV (zero Social target leakage!)
        T = {arm: float(fit_temperature_nll(work_p[arm], work_gold)) for arm in all_arms}
        tau_lin_20 = float(np.quantile(shannon_entropy(work_p["phobert_linear"]), 0.80))
        tau_pac_20 = float(np.quantile(shannon_entropy(work_p["phobert_pac"]), 0.80))
        src_params[str(s)] = {"T": T, "tau_lin_20": tau_lin_20, "tau_pac_20": tau_pac_20}

        cal_soc = {arm: temp_scale(soc_p[arm], T[arm]) for arm in all_arms}
        mask_lin = shannon_entropy(soc_p["phobert_linear"]) >= tau_lin_20
        mask_pac = shannon_entropy(soc_p["phobert_pac"]) >= tau_pac_20
        hard20, rate_lin = apply_controlled_online_cascade(
            soc_p["phobert_linear"], soc_p["xlmr_large_linear"], "entropy", tau_lin_20, "replace_allcal",
            T["phobert_linear"], T["xlmr_large_linear"]
        )
        soft20, rate_lin2 = apply_controlled_online_cascade(
            soc_p["phobert_linear"], soc_p["xlmr_large_linear"], "entropy", tau_lin_20, "soft_allcal",
            T["phobert_linear"], T["xlmr_large_linear"]
        )
        assert abs(rate_lin - float(mask_lin.mean())) < 1e-12 and abs(rate_lin2 - rate_lin) < 1e-12
        pac_soft20, rate_pac = apply_controlled_online_cascade(
            soc_p["phobert_pac"], soc_p["xlmr_large_linear"], "entropy", tau_pac_20, "soft_allcal",
            T["phobert_pac"], T["xlmr_large_linear"]
        )
        assert abs(rate_pac - float(mask_pac.mean())) < 1e-12
        full_fus = 0.5 * (cal_soc["phobert_linear"] + cal_soc["xlmr_large_linear"])

        out_map = {
            "phobert_pac_raw": soc_p["phobert_pac"],
            "phobert_linear_raw": soc_p["phobert_linear"],
            "visobert_linear_raw": soc_p["visobert_linear"],
            "xlmr_large_linear_raw": soc_p["xlmr_large_linear"],
            "phobert_pac_cal": cal_soc["phobert_pac"],
            "phobert_linear_cal": cal_soc["phobert_linear"],
            "xlmr_large_linear_cal": cal_soc["xlmr_large_linear"],
            "cascade_linear_xlmr_hard20": hard20,
            "cascade_linear_xlmr_soft20": soft20,
            "cascade_pac_xlmr_soft20": pac_soft20,
            "full_fusion_linear_xlmr": full_fus,
        }
        for name, arr in out_map.items():
            by_seed[name].append(eval_transfer_metrics(social_gold, arr))

        trans_by_seed["cascade_linear_xlmr_hard20"].append(transitions(social_gold, cal_soc["phobert_linear"], hard20, mask_lin))
        trans_by_seed["cascade_linear_xlmr_soft20"].append(transitions(social_gold, cal_soc["phobert_linear"], soft20, mask_lin))
        trans_by_seed["cascade_pac_xlmr_soft20"].append(transitions(social_gold, cal_soc["phobert_pac"], pac_soft20, mask_pac))

    # Summarize
    summary = {}
    csv_rows = []
    for name in systems:
        vals = by_seed[name]
        agg = {}
        for k in ("macro_f1", "binary_macro_f1", "off_f1", "clean_fpr", "off_to_clean", "harm_miss", "ece_15_bins", "brier", "nll", "F_count", "D_count", "S_count"):
            arr = [v[k] for v in vals]
            agg[k] = {"mean": round(statistics.mean(arr), 4), "sd": round(statistics.stdev(arr), 4)}
        if name in trans_by_seed:
            tvals = trans_by_seed[name]
            agg["transitions"] = {k: round(statistics.mean(v[k] for v in tvals), 2) for k in ("calls", "call_rate", "changed", "fixed", "harmed", "wrong_to_wrong", "net_rescues", "net_per_100_calls")}
            call_pct = round(100.0 * statistics.mean(v["call_rate"] for v in tvals), 2)
        else:
            call_pct = 100.0 if ("xlmr_large_linear" in name or "full_fusion" in name) else 0.0
        summary[name] = agg
        csv_rows.append({
            "system": name,
            "realized_xlmr_call_pct": call_pct,
            "macro_f1_mean": agg["macro_f1"]["mean"],
            "macro_f1_sd": agg["macro_f1"]["sd"],
            "binary_f1_mean": agg["binary_macro_f1"]["mean"],
            "off_f1_mean": agg["off_f1"]["mean"],
            "clean_fpr_pct": round(100.0 * agg["clean_fpr"]["mean"], 2),
            "harm_miss_pct": round(100.0 * agg["harm_miss"]["mean"], 2),
            "ece15_mean": agg["ece_15_bins"]["mean"],
            "brier_mean": agg["brier"]["mean"],
            "nll_mean": agg["nll"]["mean"],
            "F_mean": round(agg["F_count"]["mean"], 1),
            "D_mean": round(agg["D_count"]["mean"], 1),
            "S_mean": round(agg["S_count"]["mean"], 1),
        })

    write_csv(OUT_DIR / "stageA_work_to_social_4models_and_cascade.csv", csv_rows, list(csv_rows[0].keys()))
    write_json(OUT_DIR / "stageA_work_to_social_4models_and_cascade.json", {
        "scope": "Work -> Social DEV (N=2,390), 5 seeds; all temperatures T and routing thresholds tau_20 fitted STRICTLY on source Work DEV (zero target leakage, zero TEST labels).",
        "source_params": src_params,
        "summary": summary,
        "transitions_by_seed": trans_by_seed,
    })

    print("\n=== STAGE A COMPLETE: WORK -> SOCIAL (4 MODELS + CALIBRATED CASCADE, 5 SEEDS) ===")
    for r in csv_rows:
        print(f"  {r['system']:28s} | Calls={r['realized_xlmr_call_pct']:5.1f}% | F1={r['macro_f1_mean']:.4f}+/-{r['macro_f1_sd']:.4f} | OFF={r['off_f1_mean']:.4f} | FPR={r['clean_fpr_pct']:5.1f}% | ECE={r['ece15_mean']:.4f} | Brier={r['brier_mean']:.4f}")
    print("\nCascade Transitions on Social DEV (mean per seed):")
    for k, v in summary.items():
        if "transitions" in v:
            print(f"  {k:28s}: {v['transitions']}")


if __name__ == "__main__":
    main()
