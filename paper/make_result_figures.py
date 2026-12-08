"""Recreate manuscript Figures 2 and 3 from aggregate audits, without loading text."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
AUDITS = HERE.parent / "audits"
OUT = HERE / "figures"
P18 = AUDITS / "calibrated_cascade_analysis_20261123"
P19 = AUDITS / "cascade_online_e2e_v2_20261123"
P20 = AUDITS / "calibration_controlled_cascade_v3_20261123"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def rows(path):
    local = HERE / "supplement" / path.name
    if not local.is_file():
        local = HERE / path.name
    if local.is_file():
        path = local
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def foreground_for_cell(rgba):
    # Choose the WCAG higher-contrast option; black/white covers the entire scale.
    rgb = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgba[:3]]
    luma = sum(v * w for v, w in zip(rgb, (.2126, .7152, .0722)))
    return "white" if 1.05 / (luma + .05) > (luma + .05) / .05 else "black"


def functions():
    groups = [("Quoted hate rejected", "counter_quote_nh"),
              ("Counter-speech (reference)", "counter_ref_nh"),
              ("Neutral identity mention", "ident_neutral_nh"),
              ("Positive identity mention", "ident_pos_nh"),
              ("Negated hateful statement", "negate_neg_nh"),
              ("Implicit derogation", "derog_impl_h"),
              ("Dehumanization", "derog_dehum_h"),
              ("Direct threat", "threat_dir_h")]
    a = {(r["arm"], r["t_function"]): r for r in rows(P19 / "matched_aux_shc_22_funcs.csv")}
    b = {(r["model_family"], r["t_function"]): r for r in rows(P18 / "seahatecheck_22_functions.csv")}
    grid, labels = [], []
    for name, key in groups:
        pool = [a[(arm, key)] for arm in ("m0", "mts", "tperm", "srand")]
        comp = b[("vicorp_phobert_linear", key)]
        assert all(r["rows"] == comp["rows"] for r in pool)
        labels.append(f"{name} ({comp['rows']})")
        grid.append([float(r["acc_any_mean"]) for r in pool] + [float(comp["acc_any_harmful_mean"])])
    fig, ax = plt.subplots(figsize=(5.12, 3.0))
    ax.pcolormesh(np.arange(6) - .5, np.arange(9) - .5, grid,
                  cmap="Blues", vmin=0, vmax=1, rasterized=False)
    ax.invert_yaxis()
    ax.set_xticks(range(5), ["Main", "Both", "Perm.", "Rand.", "Linear"])
    ax.set_yticks(range(8), labels)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.axvline(3.5, color="#303030", linewidth=1.2)
    for i, line in enumerate(grid):
        for j, val in enumerate(line):
            ax.text(j, i, f"{100*val:.0f}", ha="center", va="center",
                    color=foreground_for_cell(matplotlib.colormaps["Blues"](val)))
    fig.subplots_adjust(left=.43, right=.99, top=.91, bottom=.02)
    fig.savefig(OUT / "Fig2.pdf")
    plt.close(fig)


def costs():
    profile = HERE / "supplement" / "latency_profile.json"
    if not profile.is_file():
        profile = HERE / profile.name
    src = json.loads(profile.read_text(encoding="utf-8-sig"))
    data = src["streaming_batch1_500_rows"]
    perf = {r["system"]: r for r in rows(P20 / "cal_controlled_arms.csv")}
    labels = ["Stage 1", "Soft 10%", "Soft 20%", "Soft 30%", "Ensemble"]
    keys = ["phobert_linear_cal"] + [f"online_entropy_soft_allcal_tau{i}" for i in (10, 20, 30)] + ["full_ensemble_allcal"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(5.12, 3.85))
    y = np.arange(5)
    a.errorbar([float(perf[k]["macro_f1_mean"]) for k in keys], y,
               xerr=[float(perf[k]["macro_f1_sd"]) for k in keys], fmt="o", capsize=3, color="#176b71")
    a.set(yticks=y, yticklabels=labels, xlabel="ViCorpReviews Macro-F1 (mean and seed SD)", xlim=(.752, .792))
    a.set_title("(a)  Calibrated operating points", loc="left", fontsize=9)
    keys = ["phobert_linear", "online_cascade_tau10", "online_cascade_tau20", "xlmr_large_linear", "full_ensemble_100pct"]
    for i, k in enumerate(keys):
        t = data[k]["total"]
        b.plot([t["mean_ms"],t["p95_ms"]],[i,i], color="#bababa", zorder=1)
        b.scatter(t["mean_ms"], i, color="#176b71", s=23, label="Mean" if i == 0 else None)
        b.scatter(t["p95_ms"], i, color="#914420", marker="D", s=20, label="95th percentile" if i == 0 else None)
    b.set(yticks=y, yticklabels=["Stage 1", "Cascade 10%", "Cascade 20%", "XLM-R", "Ensemble"],
          xlabel="Single-request latency (ms)", xlim=(10, 66))
    b.set_title("(b)  Measured routing path", loc="left", fontsize=9)
    b.legend(loc="lower right", bbox_to_anchor=(1, 1.045), frameon=False,
             fontsize=8, ncol=2, borderaxespad=0)
    for ax in (a,b):
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.18)
    fig.subplots_adjust(left=.23, right=.98, bottom=.13, top=.94, hspace=.93)
    fig.savefig(OUT / "Fig3.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    functions()
    costs()
