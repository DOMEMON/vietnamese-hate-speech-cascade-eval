"""Export Thầy Tùng's in-domain Official Work TEST flip breakdown (Fixed/Harmed/Wrong->Wrong)
and Thầy Hường's raw per-seed 3x3 confusion count CSVs for ESM_1.zip.

Pure lightweight CPU read-only analysis over cached probabilities (zero GPU usage).
"""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "audits" / "jiis_revision_20261218"
MASTER_PATH = AUD / "official_test_locked" / "official_test_locked_master.json"
PROB_DIR = AUD / "official_test_locked" / "prob_cache_private"
OUT_CONF = AUD / "official_test_locked" / "official_test_confusion_by_seed.csv"
OUT_FLIPS = AUD / "official_test_locked" / "official_work_test_indomain_flips.json"

SEEDS = [42, 2024, 3407, 1234, 5678]

with open(MASTER_PATH, encoding="utf-8") as f:
    master = json.load(f)

# 1. Export Thầy Hường's raw per-seed 3x3 confusion counts CSV (Official TEST)
rows = []
for cond_key, info in master["pac_official_test_confusions"].items():
    for seed_str, cm in info["by_seed_cm"].items():
        cm_arr = np.asarray(cm, dtype=int)
        F = int(cm_arr[0, 1] + cm_arr[0, 2])
        D = int(cm_arr[1, 0] + cm_arr[2, 0])
        S = int(cm_arr[1, 2] + cm_arr[2, 1])
        m = info["by_seed_metrics"][seed_str]
        rows.append({
            "condition": cond_key,
            "architecture": "phobert_pac",
            "seed": int(seed_str),
            "C_to_C": int(cm_arr[0, 0]), "C_to_O": int(cm_arr[0, 1]), "C_to_H": int(cm_arr[0, 2]),
            "O_to_C": int(cm_arr[1, 0]), "O_to_O": int(cm_arr[1, 1]), "O_to_H": int(cm_arr[1, 2]),
            "H_to_C": int(cm_arr[2, 0]), "H_to_O": int(cm_arr[2, 1]), "H_to_H": int(cm_arr[2, 2]),
            "F_false_alarms": F, "D_missed_harm": D, "S_severity_swaps": S,
            "E2_binary_errors": F + D, "E3_three_class_errors": F + D + S,
            "macro_f1": round(m["macro_f1"], 4), "binary_macro_f1": round(m["binary_macro_f1"], 4),
            "off_f1": round(m["off_f1"], 4), "hate_f1": round(m["hate_f1"], 4),
            "clean_fpr": round(m["clean_fpr"], 4),
        })

with open(OUT_CONF, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"[OK] Wrote {OUT_CONF} ({len(rows)} rows)")

# 2. Exact in-domain Official Work TEST flips (Fixed / Harmed / Wrong->Wrong)
VICORP_MAP = {"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2}
work_test_csv_path = ROOT / "data" / "raw" / "vicorpreviews_received_20261011" / "hsd_dataset_test.csv"
with open(work_test_csv_path, encoding="utf-8-sig", newline="") as f:
    test_records = list(csv.DictReader(f))
gold = np.array([VICORP_MAP[r["category"].strip().upper()] for r in test_records], dtype=int)
assert len(gold) == 2122 and np.bincount(gold).tolist() == [1324, 385, 413], f"Unexpected gold support: {np.bincount(gold).tolist()}"

dev_analysis = json.loads((ROOT / "audits" / "review_dev_5seeds_20261214" / "analysis.json").read_text(encoding="utf-8"))

def temp_scale(p, T):
    p = np.clip(p, 1e-12, 1.0)
    q = np.power(p, 1.0 / T)
    return q / q.sum(axis=1, keepdims=True)

def entropy(p):
    p = np.clip(p, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)

flips_summary = {}
for sys_name, stage1_arm, rule in [
    ("linear_20_soft", "phobert_linear", "soft"),
    ("linear_20_hard", "phobert_linear", "replace"),
    ("pac_20_soft", "phobert_pac", "soft"),
]:
    per_seed = []
    tot_calls = tot_fixed = tot_harmed = tot_w2w = 0
    by_class_net = [0, 0, 0]
    for s in SEEDS:
        fit = dev_analysis["by_seed"][str(s)]
        p1 = np.load(PROB_DIR / f"work_{stage1_arm}_seed{s}_on_work_test.npy")
        p2 = np.load(PROB_DIR / f"work_xlmr_large_linear_seed{s}_on_work_test.npy")
        tau = fit["thresholds"][f"{stage1_arm}_20"]
        t1 = fit["temperatures"][stage1_arm]
        t2 = fit["temperatures"]["xlmr_large_linear"]
        mask = entropy(p1) >= tau
        c1 = temp_scale(p1, t1)
        c2 = temp_scale(p2, t2)
        final = c1.copy()
        if rule == "soft":
            final[mask] = 0.5 * (c1[mask] + c2[mask])
        else:
            final[mask] = c2[mask]
        before = c1.argmax(1)
        after = final.argmax(1)
        changed = before != after
        fixed = (before != gold) & (after == gold)
        harmed = (before == gold) & (after != gold)
        w2w = changed & ~fixed & ~harmed
        calls = int(mask.sum())
        f_n, h_n, w_n = int(fixed.sum()), int(harmed.sum()), int(w2w.sum())
        tot_calls += calls; tot_fixed += f_n; tot_harmed += h_n; tot_w2w += w_n
        for cls in range(3):
            by_class_net[cls] += int((fixed & (gold == cls)).sum()) - int((harmed & (gold == cls)).sum())
        per_seed.append({
            "seed": s, "calls": calls, "call_rate_pct": round(100.0 * calls / len(gold), 2),
            "fixed": f_n, "harmed": h_n, "wrong_to_wrong": w_n,
            "net_rescues": f_n - h_n,
            "net_per_100_calls": round(100.0 * (f_n - h_n) / calls, 2),
        })
    flips_summary[sys_name] = {
        "total_calls_5seeds": tot_calls,
        "mean_calls_per_seed": round(tot_calls / 5.0, 1),
        "total_fixed_5seeds": tot_fixed,
        "total_harmed_5seeds": tot_harmed,
        "total_wrong_to_wrong_5seeds": tot_w2w,
        "mean_fixed_per_seed": round(tot_fixed / 5.0, 1),
        "mean_harmed_per_seed": round(tot_harmed / 5.0, 1),
        "mean_w2w_per_seed": round(tot_w2w / 5.0, 1),
        "total_net_rescues_5seeds": tot_fixed - tot_harmed,
        "mean_net_rescues_per_seed": round((tot_fixed - tot_harmed) / 5.0, 1),
        "net_per_100_calls": round(100.0 * (tot_fixed - tot_harmed) / tot_calls, 2),
        "net_by_true_class_5seeds": {"CLEAN": by_class_net[0], "OFFENSIVE": by_class_net[1], "HATE": by_class_net[2]},
        "per_seed": per_seed,
    }
    print(f"{sys_name:16s} | calls={tot_calls/5:.1f}/seed | fixed={tot_fixed/5:.1f} harmed={tot_harmed/5:.1f} w2w={tot_w2w/5:.1f} | net=+{tot_fixed-tot_harmed} (5 seeds) = +{(tot_fixed-tot_harmed)/tot_calls*100:.2f}/100 calls | by_cls={by_class_net}")

OUT_FLIPS.write_text(json.dumps(flips_summary, indent=2), encoding="utf-8")
print(f"[OK] Wrote {OUT_FLIPS}")
