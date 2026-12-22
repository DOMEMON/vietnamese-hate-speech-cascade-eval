"""Render final JIIS publication figures from LOCKED 5-seed Official TEST & verified overnight CSVs:
- Fig. 3: Four 3x3 confusion matrices on Official TEST (5-seed means, shared color scale, non-bold (a)-(d) per G28).
- Fig. 4: Two-panel per-class F1 dumbbell plot (Native vs Transfer on Official TEST, G29).
- Fig. 5: Two-panel stacked error composition per 1,000 comments (F, D, S — zero negative numbers per G24/G29)
          + multi-architecture Official TEST transfer comparison.
- Fig. 6 (polished): Few-shot adaptation curve with clean non-overlapping top legend.
- Fig. S1: Official Work TEST (2,122) 15-bin reliability diagram with bin counts (G02/G29).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "audits" / "jiis_revision_20261218"
TEST_DIR = AUDIT_DIR / "official_test_locked"
PROB_CACHE = TEST_DIR / "prob_cache_private"
FIG_DIR = AUDIT_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def draw_fig3_confusion_matrices(master: dict) -> None:
    cms = master["pac_official_test_confusions"]
    panels = [
        ("work_to_work", "(a) Workplace → Workplace TEST (n = 2,122)"),
        ("social_to_work", "(b) Social → Workplace TEST (n = 2,122)"),
        ("social_to_social", "(c) Social → Social TEST (n = 5,702)"),
        ("work_to_social", "(d) Workplace → Social TEST (n = 5,702)"),
    ]
    cls_short = ["CLEAN", "OFF", "HATE"]

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.6), gridspec_kw={"wspace": 0.34, "hspace": 0.34})
    im_ref = None
    for ax, (key, title) in zip(axes.flat, panels):
        sup = cms[key]["support"]
        mean_cm = np.asarray(cms[key]["mean_cm"], dtype=float)
        row_pct = 100.0 * mean_cm / np.maximum(1.0, mean_cm.sum(axis=1, keepdims=True))
        im_ref = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")

        for i in range(3):
            for j in range(3):
                pct = row_pct[i, j]
                cnt = mean_cm[i, j]
                col = "white" if pct >= 55 else "#1C2833"
                ax.text(j, i, f"{pct:.1f}%\n({cnt:.1f})", ha="center", va="center",
                        fontsize=7.9, color=col, fontweight="bold" if i == j else "normal")

        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(cls_short)
        ax.set_yticklabels([f"{c}\n({s:,})" for c, s in zip(cls_short, sup)])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Gold label (support)")
        # Non-bold panel label (a)-(d) strictly per G28!
        ax.set_title(title, fontsize=8.8, fontweight="normal", pad=7)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="#D5D8DC", linewidth=0.7)
        ax.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im_ref, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03)
    cbar.set_label("Row-normalized prediction rate (%)", fontsize=8.4)
    fig.savefig(FIG_DIR / "fig3_confusion_matrices_test.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG_DIR / "fig3_confusion_matrices_test.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("Saved fig3_confusion_matrices_test.pdf/.png", flush=True)


def draw_fig4_dumbbell(master: dict) -> None:
    tb = master["tableB_bidirectional_transfer"]

    def get_row(dst: str, arch: str, src: str) -> dict:
        return next(r for r in tb if r["destination"] == dst and r["architecture"] == arch and r["source"] == src)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), gridspec_kw={"wspace": 0.28})
    metrics = [("clean_f1_mean", "CLEAN F1"), ("off_f1_mean", "OFFENSIVE F1"), ("hate_f1_mean", "HATE F1"), ("macro_f1_mean", "Macro-F1"), ("binary_f1_mean", "Binary Harm F1")]
    y = np.arange(len(metrics))[::-1]

    panels = [
        ("Work_TEST_2122", "work", "social", "(a) Destination: Workplace TEST (n = 2,122)", "Native Work → Work", "Transfer Social → Work"),
        ("Social_TEST_5702", "social", "work", "(b) Destination: Social TEST (n = 5,702)", "Native Social → Social", "Transfer Work → Social"),
    ]
    for ax, (dst, nat_src, crs_src, title, nat_lbl, crs_lbl) in zip(axes, panels):
        rn = get_row(dst, "phobert_pac", nat_src)
        rc = get_row(dst, "phobert_pac", crs_src)
        nat_vals = [rn[k] for k, _ in metrics]
        crs_vals = [rc[k] for k, _ in metrics]

        for yi, nv, cv in zip(y, nat_vals, crs_vals):
            ax.plot([cv, nv], [yi, yi], color="#7F8C8D", lw=2.2, zorder=1)
            drop = nv - cv
            mid = 0.5 * (cv + nv)
            ax.text(mid, yi + 0.16, f"↓ {drop:.3f}", ha="center", va="bottom", fontsize=7.3, color="#922B21", fontweight="bold")

        ax.scatter(nat_vals, y, s=68, color="#1B4F72", zorder=3, label=nat_lbl)
        ax.scatter(crs_vals, y, s=68, color="#C0392B", marker="D", zorder=3, label=crs_lbl)
        for yi, nv, cv in zip(y, nat_vals, crs_vals):
            ax.text(nv + 0.018, yi, f"{nv:.3f}", va="center", ha="left", fontsize=7.3, color="#1B4F72")
            ax.text(max(0.02, cv - 0.018), yi, f"{cv:.3f}", va="center", ha="right", fontsize=7.3, color="#922B21")

        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl in metrics])
        ax.set_xlim(0.0, 1.05)
        ax.set_ylim(-0.55, 4.68)
        ax.set_xlabel("F1 score (PAC, 5-seed mean)")
        ax.set_title(title, fontsize=8.8, fontweight="normal", pad=8)
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    fig.savefig(FIG_DIR / "fig4_dumbbell_class_f1_test.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig4_dumbbell_class_f1_test.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig4_dumbbell_class_f1_test.pdf/.png", flush=True)


def draw_fig5_stacked_errors_and_arch(master: dict) -> None:
    tb = master["tableB_bidirectional_transfer"]
    def get_row(dst: str, arch: str, src: str) -> dict:
        return next(r for r in tb if r["destination"] == dst and r["architecture"] == arch and r["source"] == src)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"wspace": 0.28})

    # Panel (a): Stacked F / D / S errors per 1,000 comments (PAC, Official TEST — ZERO negative numbers per G24!)
    ax = axes[0]
    bars_spec = [
        ("Work TEST\nNative", get_row("Work_TEST_2122", "phobert_pac", "work"), 2122),
        ("Work TEST\nSocial→Work", get_row("Work_TEST_2122", "phobert_pac", "social"), 2122),
        ("Social TEST\nNative", get_row("Social_TEST_5702", "phobert_pac", "social"), 5702),
        ("Social TEST\nWork→Social", get_row("Social_TEST_5702", "phobert_pac", "work"), 5702),
    ]
    x = np.arange(len(bars_spec))
    F_k = np.array([1000.0 * r["F_mean"] / n for _, r, n in bars_spec])
    D_k = np.array([1000.0 * r["D_mean"] / n for _, r, n in bars_spec])
    S_k = np.array([1000.0 * r["S_mean"] / n for _, r, n in bars_spec])

    ax.bar(x, F_k, width=0.52, color="#D35400", label="F: False alarms (CLEAN → OFF/HATE)")
    ax.bar(x, D_k, width=0.52, bottom=F_k, color="#1B4F72", label="D: Missed harm (OFF/HATE → CLEAN)")
    ax.bar(x, S_k, width=0.52, bottom=F_k + D_k, color="#7D3C98", label="S: Severity swaps (OFF ↔ HATE)")

    for i in range(len(x)):
        tot = F_k[i] + D_k[i] + S_k[i]
        ax.text(i, tot + 10, f"E₃={tot:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1C2833")
        if F_k[i] >= 35:
            ax.text(i, F_k[i] / 2, f"{F_k[i]:.0f}", ha="center", va="center", fontsize=7.4, color="white", fontweight="bold")
        if D_k[i] >= 35:
            ax.text(i, F_k[i] + D_k[i] / 2, f"{D_k[i]:.0f}", ha="center", va="center", fontsize=7.4, color="white", fontweight="bold")
        if S_k[i] >= 28:
            ax.text(i, F_k[i] + D_k[i] + S_k[i] / 2, f"{S_k[i]:.0f}", ha="center", va="center", fontsize=7.2, color="white", fontweight="bold")

    ax.axvline(1.5, color="#ABB2B9", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _ in bars_spec])
    ax.set_ylabel("Errors per 1,000 test comments (5-seed mean)")
    ax.set_ylim(0, 520)
    ax.set_title("(a) Error decomposition E₃ = F + D + S on Official TEST", fontsize=8.8, fontweight="normal", pad=8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.94)

    # Panel (b): Multi-architecture transfer on Official TEST (grouped cleanly, zero overlapping text!)
    ax2 = axes[1]
    archs = [("phobert_pac", "PAC\n(PhoBERT)"), ("phobert_linear", "Linear\n(PhoBERT)"), ("visobert_linear", "Linear\n(ViSoBERT)"), ("xlmr_large_linear", "Linear\n(XLM-R-L)")]
    x4 = np.arange(len(archs))
    w = 0.20

    s2w = [next((r["macro_f1_mean"] for r in tb if r["destination"] == "Work_TEST_2122" and r["architecture"] == a and r["source"] == "social"), np.nan) for a, _ in archs]
    s2w_sd = [next((r["macro_f1_sd"] for r in tb if r["destination"] == "Work_TEST_2122" and r["architecture"] == a and r["source"] == "social"), 0.0) for a, _ in archs]
    w2w = [next(r["macro_f1_mean"] for r in tb if r["destination"] == "Work_TEST_2122" and r["architecture"] == a and r["source"] == "work") for a, _ in archs]
    w2w_sd = [next(r["macro_f1_sd"] for r in tb if r["destination"] == "Work_TEST_2122" and r["architecture"] == a and r["source"] == "work") for a, _ in archs]
    s2s = [next((r["macro_f1_mean"] for r in tb if r["destination"] == "Social_TEST_5702" and r["architecture"] == a and r["source"] == "social"), np.nan) for a, _ in archs]
    s2s_sd = [next((r["macro_f1_sd"] for r in tb if r["destination"] == "Social_TEST_5702" and r["architecture"] == a and r["source"] == "social"), 0.0) for a, _ in archs]
    w2s = [next(r["macro_f1_mean"] for r in tb if r["destination"] == "Social_TEST_5702" and r["architecture"] == a and r["source"] == "work") for a, _ in archs]
    w2s_sd = [next(r["macro_f1_sd"] for r in tb if r["destination"] == "Social_TEST_5702" and r["architecture"] == a and r["source"] == "work") for a, _ in archs]

    ax2.bar(x4 - 1.5 * w, w2w, w, yerr=w2w_sd, capsize=2, color="#1B4F72", label="Native Work → Work TEST")
    ax2.bar(x4 - 0.5 * w, np.nan_to_num(s2w, nan=0.0), w, yerr=s2w_sd, capsize=2, color="#C0392B", label="Transfer Social → Work TEST")
    ax2.bar(x4 + 0.5 * w, np.nan_to_num(s2s, nan=0.0), w, yerr=s2s_sd, capsize=2, color="#117864", label="Native Social → Social TEST")
    ax2.bar(x4 + 1.5 * w, w2s, w, yerr=w2s_sd, capsize=2, color="#E67E22", label="Transfer Work → Social TEST")

    for i in range(4):
        ax2.text(x4[i] - 1.5 * w, w2w[i] + 0.015, f"{w2w[i]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#1B4F72")
        if not np.isnan(s2w[i]):
            ax2.text(x4[i] - 0.5 * w, s2w[i] + 0.018, f"{s2w[i]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#922B21")
        if not np.isnan(s2s[i]):
            ax2.text(x4[i] + 0.5 * w, s2s[i] + 0.015, f"{s2s[i]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#117864")
        ax2.text(x4[i] + 1.5 * w, w2s[i] + 0.015, f"{w2s[i]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#A04000")

    ax2.set_xticks(x4)
    ax2.set_xticklabels([lbl for _, lbl in archs])
    ax2.set_ylim(0, 0.98)
    ax2.set_ylabel("Macro-F1 (5-seed mean ± SD)")
    ax2.set_title("(b) Architecture-independent collapse on Official TEST", fontsize=8.8, fontweight="normal", pad=8)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.94)

    fig.savefig(FIG_DIR / "fig5_stacked_errors_and_arch_test.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig5_stacked_errors_and_arch_test.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig5_stacked_errors_and_arch_test.pdf/.png", flush=True)


def draw_fig6_fewshot_polished() -> None:
    rows_all = []
    with (AUDIT_DIR / "ct05b_fewshot_curve.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows_all.append({k: (int(v) if k in ("n_target", "n_seeds") else (float(v) if k != "direction" else v)) for k, v in r.items()})

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), gridspec_kw={"wspace": 0.34})
    configs = [
        ("social_to_work", "(a) Social → Workplace (ViCorpReviews DEV)", "off_to_clean", "OFF → CLEAN miss (%)", "#C0392B"),
        ("work_to_social", "(b) Workplace → Social (ViHSD DEV)", "clean_fpr", "CLEAN false-alarm rate (%)", "#D35400"),
    ]
    for ax, (dir_key, title, err_key, err_lbl, err_col) in zip(axes, configs):
        rows = sorted([r for r in rows_all if r["direction"] == dir_key], key=lambda x: x["n_target"])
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
        ax.set_ylim(0.0, 0.96)
        ax.grid(axis="y", alpha=0.3)

        ax_r = ax.twinx()
        l3 = ax_r.errorbar(xs, err, yerr=err_sd, marker="^", lw=1.8, linestyle=":", capsize=3, color=err_col, label=err_lbl)
        ax_r.set_ylabel(err_lbl, color=err_col)
        ax_r.set_ylim(0, 100)

        ax.set_title(title, fontsize=8.8, fontweight="normal", pad=26)
        lines = [l1, l2, l3]
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=7.0, frameon=False)

    fig.savefig(FIG_DIR / "fig_fewshot_curve.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig_fewshot_curve.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved polished fig_fewshot_curve.pdf/.png", flush=True)


def draw_figS1_reliability_test() -> None:
    """15-bin Reliability Diagram on Official Work TEST (2,122, pooled across 5 seeds with bin counts)."""
    import sys
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from tools.audit_common import read_csv
    from tools.evaluate_calibration_controlled_cascade_v3_20261123 import apply_controlled_online_cascade, fit_temperature_nll, shannon_entropy, temp_scale
    from src import full_data_benchmark as p16, review_extension as ext

    SEEDS = [42, 2024, 3407, 1234, 5678]
    VICORP_MAP = {"CLEAN": 0, "OFFENSIVE": 1, "HATE": 2}
    _, wtest_csv = read_csv(ROOT / "data/raw/vicorpreviews_received_20261011/hsd_dataset_test.csv")
    gold_t = np.array([VICORP_MAP[r["category"].strip()] for r in wtest_csv], dtype=int)

    old_c, ext_c = p16.master_config(), ext.master_config()
    bundle = load_json(ROOT / ext_c["data_dir"] / "phobert/bundle.json")
    cohort = sorted(bundle["splits"]["dev"]["rows"], key=lambda r: r["row_id"])
    gold_d = np.array([int(r["main_label"]) for r in cohort], dtype=int)

    def load_jsonl(p: Path):
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    pooled = {k: ([], []) for k in ("PAC (cal)", "Linear (cal)", "Hard 20% (cal)", "Soft 20% (cal)")}
    for s in SEEDS:
        T = {}
        dev_p = {}
        for arm in ("phobert_linear", "phobert_pac", "xlmr_large_linear"):
            folder = ext.run_folder(ext_c, arm, s) if (arm, s) in ext.PLAN else p16.run_folder(old_c, arm, s)
            rows = sorted(load_jsonl(folder / "dev_predictions.jsonl"), key=lambda r: r["row_id"])
            dev_p[arm] = np.asarray([r["probabilities"] for r in rows], dtype=np.float64)
            T[arm] = float(fit_temperature_nll(dev_p[arm], gold_d))
        tau20 = float(np.quantile(shannon_entropy(dev_p["phobert_linear"]), 0.80))

        p_lin = np.load(PROB_CACHE / f"work_phobert_linear_seed{s}_on_work_test.npy")
        p_pac = np.load(PROB_CACHE / f"work_phobert_pac_seed{s}_on_work_test.npy")
        p_xlm = np.load(PROB_CACHE / f"work_xlmr_large_linear_seed{s}_on_work_test.npy")
        c_lin = temp_scale(p_lin, T["phobert_linear"])
        c_pac = temp_scale(p_pac, T["phobert_pac"])
        h20, _ = apply_controlled_online_cascade(p_lin, p_xlm, "entropy", tau20, "replace_allcal", T["phobert_linear"], T["xlmr_large_linear"])
        s20, _ = apply_controlled_online_cascade(p_lin, p_xlm, "entropy", tau20, "soft_allcal", T["phobert_linear"], T["xlmr_large_linear"])

        for nm, arr in (("PAC (cal)", c_pac), ("Linear (cal)", c_lin), ("Hard 20% (cal)", h20), ("Soft 20% (cal)", s20)):
            pooled[nm][0].append(arr.max(1))
            pooled[nm][1].append((arr.argmax(1) == gold_t).astype(float))

    bins = np.linspace(0.0, 1.0, 16)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, label="Perfect calibration")
    styles = [("PAC (cal)", "#117864", "o"), ("Linear (cal)", "#7D3C98", "s"), ("Hard 20% (cal)", "#C0392B", "^"), ("Soft 20% (cal)", "#1B4F72", "D")]
    pac_counts = None
    for nm, col, mk in styles:
        conf = np.concatenate(pooled[nm][0])
        acc = np.concatenate(pooled[nm][1])
        xs, ys, cnts = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
            cnts.append(int(m.sum() / len(SEEDS)))
            if m.sum() >= 25:
                xs.append(float(conf[m].mean()))
                ys.append(float(acc[m].mean()))
        if nm == "PAC (cal)":
            pac_counts = cnts
        ax.plot(xs, ys, marker=mk, lw=1.8, markersize=5, color=col, label=nm)
    ax.set_xlim(0.30, 1.02)
    ax.set_ylim(0.30, 1.02)
    ax.set_xlabel("Mean predicted confidence (15 equal-width bins)")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("(a) Reliability diagram on Workplace TEST (5 seeds)", fontsize=8.8, fontweight="normal", pad=8)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.5)

    ax2 = axes[1]
    centers = 0.5 * (bins[:-1] + bins[1:])
    ax2.bar(centers, pac_counts, width=0.055, color="#1B4F72", alpha=0.85, edgecolor="#17202A", linewidth=0.5)
    for c, v in zip(centers, pac_counts):
        if v >= 20:
            ax2.text(c, v + 22, f"{v}", ha="center", va="bottom", fontsize=6.6)
    ax2.set_xlim(0.30, 1.02)
    ax2.set_xlabel("Confidence bin center (PAC calibrated)")
    ax2.set_ylabel("Mean test comments per bin (of 2,122)")
    ax2.set_title("(b) Confidence distribution (bin support)", fontsize=8.8, fontweight="normal", pad=8)
    ax2.grid(axis="y", alpha=0.3)

    fig.savefig(FIG_DIR / "figS1_reliability_diagram_test.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "figS1_reliability_diagram_test.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved figS1_reliability_diagram_test.pdf/.png", flush=True)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    master = load_json(TEST_DIR / "official_test_locked_master.json")
    draw_fig3_confusion_matrices(master)
    draw_fig4_dumbbell(master)
    draw_fig5_stacked_errors_and_arch(master)
    draw_fig6_fewshot_polished()
    draw_figS1_reliability_test()
    print("=== ALL FINAL FIGURES RENDERED ===", flush=True)


if __name__ == "__main__":
    main()
