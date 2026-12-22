import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "audits" / "review_latency_20261214"
SEEDS = [42, 2024, 3407, 1234, 5678]
DATA = {s: json.loads((D / f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS}

SYS_ORDER = [
    "visobert_linear", "phobert_linear", "phobert_pac", "xlmr_large_linear",
    "phobert_linear_10_soft", "phobert_linear_20_replace", "phobert_linear_20_soft",
    "phobert_linear_30_soft", "phobert_pac_20_soft", "full_fusion",
]

summary = {}
rows = []
for name in SYS_ORDER:
    means = [DATA[s]["systems"][name]["mean_ms"] for s in SEEDS]
    meds = [DATA[s]["systems"][name]["median_ms"] for s in SEEDS]
    p95s = [DATA[s]["systems"][name]["p95_ms"] for s in SEEDS]
    p99s = [DATA[s]["systems"][name]["p99_ms"] for s in SEEDS]
    rates = [DATA[s]["systems"][name]["stage2_call_rate"] * 100.0 for s in SEEDS]
    mism = sum(DATA[s]["systems"][name]["online_oracle_mismatches"] for s in SEEDS)
    params_m = DATA[42]["systems"][name]["system_parameters"] / 1e6
    s2_ms = [DATA[s]["systems"][name]["stage2_called_ms"]["mean_ms"] for s in SEEDS if DATA[s]["systems"][name]["stage2_called_ms"]]
    s1_ms = [DATA[s]["systems"][name]["no_stage2_ms"]["mean_ms"] for s in SEEDS if DATA[s]["systems"][name]["no_stage2_ms"]]
    row = {
        "system": name,
        "params_M": round(params_m, 1),
        "realized_call_pct_mean": round(float(np.mean(rates)), 2),
        "mean_ms_mean": round(float(np.mean(means)), 2),
        "mean_ms_sd": round(float(np.std(means, ddof=1)), 2),
        "median_ms_mean": round(float(np.mean(meds)), 2),
        "p95_ms_mean": round(float(np.mean(p95s)), 2),
        "p99_ms_mean": round(float(np.mean(p99s)), 2),
        "rows_per_sec_mean": round(float(1000.0 / np.mean(means)), 1),
        "stage2_called_mean_ms": round(float(np.mean(s2_ms)), 2) if s2_ms else None,
        "no_stage2_mean_ms": round(float(np.mean(s1_ms)), 2) if s1_ms else None,
        "online_oracle_mismatches_total": int(mism),
    }
    summary[name] = row
    rows.append(row)
    print(f"{name:26s} | {params_m:5.1f}M | call={row['realized_call_pct_mean']:5.1f}% | mean={row['mean_ms_mean']:5.2f}+-{row['mean_ms_sd']:4.2f} ms | p50={row['median_ms_mean']:5.2f} | p95={row['p95_ms_mean']:5.2f} | rps={row['rows_per_sec_mean']:4.1f} | mism={mism}")

ff = summary["full_fusion"]["mean_ms_mean"]
xl = summary["xlmr_large_linear"]["mean_ms_mean"]
pc = summary["phobert_pac"]["mean_ms_mean"]
print("---SPEEDUPS---")
for k in ("phobert_linear_20_soft", "phobert_pac_20_soft"):
    m = summary[k]["mean_ms_mean"]
    print(f"{k}: vs full_fusion={ff/m:.2f}x | vs xlmr={xl/m:.2f}x | vs pac_overhead={m/pc:.2f}x (p95={summary[k]['p95_ms_mean']} vs pac_p95={summary['phobert_pac']['p95_ms_mean']})")

(D / "p23_5seed_latency_summary.json").write_text(
    json.dumps({
        "hardware": DATA[42]["runtime"]["gpu"],
        "protocol": "P23 fully calibrated batch-1, padded 256, 512 SHA-256 ordered Work DEV rows x 3 passes x 5 seeds (16 warmup), strict deterministic CUDA eager attention",
        "systems": summary,
    }, indent=2),
    encoding="utf-8",
)
with open(D / "p23_5seed_latency_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("[OK] Saved p23_5seed_latency_summary.json and .csv")
