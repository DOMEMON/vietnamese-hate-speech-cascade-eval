"""Export static research figures from the verified eighteen-run dev analysis."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json, sha256, write_json

DIRECTORY = ROOT / "audits/content_controls_analysis_v1"
ARMS = ("m0", "mt", "ms", "mts", "tperm", "srand")
NAMES = ("M0", "MT", "MS", "MTS", "TPerm", "SRand")


def main():
    path = DIRECTORY / "analysis.json"
    digest = sha256(path)
    report = read_json(path)
    if not report["all_eighteen_prediction_metrics_reproduced"] or report["test_loaded"]:
        raise ValueError("Require complete verified dev analysis")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.8))
    x = np.arange(len(ARMS))
    summary = report["summary"]
    ax = axes[0, 0]
    means = [summary[a]["macro_f1"]["mean"] for a in ARMS]
    deviations = [summary[a]["macro_f1"]["sample_sd"] for a in ARMS]
    ax.errorbar(x, means, yerr=deviations, fmt="o", color="#222222", capsize=4, label="Mean +/- sample SD", zorder=4)
    for offset, seed, color in zip((-0.12, 0, 0.12), (42, 2024, 3407), ("#4477AA", "#228833", "#CC6677")):
        ax.scatter(x + offset, [summary[a]["macro_f1_by_seed"][str(seed)] for a in ARMS], s=32,
                   color=color, label=f"Seed {seed}", zorder=5)
    ax.set_xticks(x, NAMES)
    ax.set_ylabel("Primary-dev Macro-F1")
    ax.set_ylim(0.63, 0.70)
    ax.set_title("A. Same graph, paired seeds", loc="left", fontweight="bold")
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    ax.grid(axis="y", alpha=0.2)

    ax = axes[0, 1]
    for offset, label, color in ((-0.19, "OFFENSIVE", "#4477AA"), (0.19, "HATE", "#CC6677")):
        ax.bar(x + offset, [summary[a]["classes"][label]["f1"]["mean"] for a in ARMS], width=0.36,
               yerr=[summary[a]["classes"][label]["f1"]["sample_sd"] for a in ARMS],
               capsize=3, color=color, label=label, zorder=3)
    ax.set_xticks(x, NAMES)
    ax.set_ylabel("Mean class F1 +/- sample SD")
    ax.set_ylim(0, 0.72)
    ax.set_title("B. Harmful class performance", loc="left", fontweight="bold")
    ax.legend(fontsize=9, loc="upper center", ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1, 0]
    contrasts = ("mts-m0", "mts-tperm", "mts-srand")
    for i, name in enumerate(contrasts):
        mean = report["contrasts"][name]["mean"] * 100
        low, high = np.asarray(report["bootstrap"]["contrasts"][name]["mean_over_fixed_seeds"]["macro_f1"]) * 100
        ax.plot([low, high], [i, i], linewidth=2.5, color="#4477AA")
        ax.scatter(mean, i, s=42, color="#222222", zorder=4)
        ax.annotate(f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]", (mean, i), xytext=(0, 11),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.axvline(0, color="#777777", linestyle="--", linewidth=1)
    ax.set_yticks(range(3), ("MTS - M0", "MTS - TPerm", "MTS - SRand"))
    ax.set_ylim(-0.6, 2.7)
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 difference (percentage points)")
    ax.set_title("C. Conditional dev bootstrap 95% intervals", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)

    ax = axes[1, 1]
    for offset, key, label, color in ((-0.25, "mean_off_to_clean", "OFF -> CLEAN", "#4477AA"),
                                    (0, "mean_hate_to_clean", "HATE -> CLEAN", "#CC6677"),
                                    (0.25, "mean_clean_to_harmful", "CLEAN -> harmful", "#228833")):
        ax.bar(x + offset, [summary[a][key] for a in ARMS], width=0.23, color=color, label=label, zorder=3)
    ax.set_xticks(x, NAMES)
    ax.set_ylabel("Mean error count per run")
    ax.set_ylim(0, 125)
    ax.set_title("D. Missed harm and false alarms", loc="left", fontweight="bold")
    ax.legend(fontsize=8, ncol=1)
    ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Annotation content controls on guarded ViHSD development data", fontsize=15, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.15, top=0.92, wspace=0.34, hspace=0.36)
    fig.text(0.09, 0.04, "2,390 dev groups; support CLEAN=2,040 / OFFENSIVE=149 / HATE=201; three paired training seeds.\n"
             "Intervals fix selected checkpoints and seeds: no selection correction, multiple-comparison correction, or independent confirmation.\n"
             "TPerm preserves class/availability; SRand preserves positive counts. Five epochs per run; test remains locked.",
             fontsize=9, color="#444444", va="bottom")
    figure_paths = [DIRECTORY / "content_controls_overview.png", DIRECTORY / "content_controls_overview.pdf"]
    for output in figure_paths:
        fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    if sha256(path) != digest:
        raise ValueError("Analysis changed during figure export")
    write_json(DIRECTORY / "figure_manifest.json", {"analysis_sha256": digest,
               "plot_script_sha256": sha256(Path(__file__)), "matplotlib_version": matplotlib.__version__,
               "figures_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in figure_paths}, "test_loaded": False})
    print("Exported research figures: " + ", ".join(p.name for p in figure_paths))


if __name__ == "__main__":
    main()
