"""Standalone scientific figures from verified native development results."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_common import ROOT, read_json, sha256, write_json

DIRECTORY = ROOT / "audits/vicorpreviews_native_analysis_v1"


def main():
    path = DIRECTORY / "analysis.json"
    digest = sha256(path)
    report = read_json(path)
    if report["test_loaded"] or not report["all_six_primary_and_span_metrics_reproduced"]:
        raise ValueError("Verified native development analysis required")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.0))
    arms = ("m0", "ms")
    colors = ("#4477AA", "#228833")
    summary = report["summary"]
    ax = axes[0, 0]
    for seed, color in zip((42, 2024, 3407), ("#4477AA", "#228833", "#CC6677")):
        values = [summary[a]["macro_f1_by_seed"][str(seed)] for a in arms]
        ax.plot([0, 1], values, "o-", label=f"Seed {seed}", color=color, alpha=0.9)
    means = [summary[a]["macro_f1"]["mean"] for a in arms]
    deviations = [summary[a]["macro_f1"]["sample_sd"] for a in arms]
    ax.errorbar([0.06, 1.06], means, yerr=deviations, fmt="s", capsize=4, color="#222222", label="Mean +/- SD")
    ax.set_xticks([0, 1], ["M0", "MS"])
    ax.set_xlim(-0.25, 1.4)
    ax.set_ylim(0.774, 0.790)
    ax.set_ylabel("Primary-dev Macro-F1")
    ax.set_title("A. Paired seed outcomes", loc="left", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[0, 1]
    x = np.arange(2)
    for offset, arm, color in zip((-0.18, 0.18), arms, colors):
        labels = ("OFFENSIVE", "HATE")
        ax.bar(x + offset, [summary[arm]["classes"][label]["recall"]["mean"] for label in labels], width=0.34,
               yerr=[summary[arm]["classes"][label]["recall"]["sample_sd"] for label in labels], capsize=4,
               label=arm.upper(), color=color, zorder=3)
    ax.set_xticks(x, ["OFFENSIVE", "HATE"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean recall +/- sample SD")
    ax.set_title("B. Severity recall trade-off", loc="left", fontweight="bold")
    ax.legend(ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1, 0]
    for arm, color in zip(arms, colors):
        curve = summary[arm]["epoch_curve"]
        ax.plot([r["epoch"] for r in curve], [r["macro_f1"]["mean"] for r in curve], "o-", color=color, label=arm.upper())
    ax.axvline(4, linestyle="--", color="#888888", label="DRW starts")
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean dev Macro-F1, fixed epoch")
    ax.set_ylim(0.68, 0.80)
    ax.set_title("C. Training history", loc="left", fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1, 1]
    for offset, key, label, color in ((-0.18, "positive_gold_mean_character_f1", "Positive-only character F1", "#4477AA"),
                                    (0.18, "empty_gold_false_positive_rate", "Empty-gold FPR (lower better)", "#CC6677")):
        ax.bar(x + offset, [summary[a]["span_metrics"][key]["mean"] for a in arms], width=0.34,
               yerr=[summary[a]["span_metrics"][key]["sample_sd"] for a in arms], capsize=3, color=color, label=label, zorder=3)
    ax.set_xticks(x, ["M0\nunsupervised span head", "MS\nsupervised span head"])
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Supported native-dev span diagnostic")
    ax.set_title("D. Span localization and false alarms", loc="left", fontweight="bold")
    ax.legend(fontsize=8, loc="upper center", frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ci = report["bootstrap"]["mean_over_fixed_seeds"]["macro_f1"]
    delta = report["ms_minus_m0"]["mean"]
    fig.suptitle("Native ViCorpReviews: matched classification and span supervision", fontsize=14, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.17, top=0.92, wspace=0.33, hspace=0.35)
    fig.text(0.09, 0.035, f"MS-M0 mean Macro-F1 delta {delta:+.5f}; conditional grouped-dev 95% interval [{ci[0]:+.5f}, {ci[1]:+.5f}].\n"
             "2,120 dev rows / 2,118 components; three fixed paired seeds; checkpoints selected on dev; test remains locked.\n"
             "Span scoring: 608 positive / 1,287 empty known-gold projected rows. Unknown gold and failed projections remain explicit.\n"
             "M0 span head is an unsupervised diagnostic. No official span-equivalence, faithfulness, or confirmatory significance claim.",
             fontsize=9, color="#444444", va="bottom")
    paths = [DIRECTORY / "vicorpreviews_native_overview.png", DIRECTORY / "vicorpreviews_native_overview.pdf"]
    for output in paths:
        fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    if sha256(path) != digest:
        raise ValueError("Native analysis changed during figure export")
    write_json(DIRECTORY / "figure_manifest.json", {"analysis_sha256": digest, "script_sha256": sha256(Path(__file__)),
               "matplotlib_version": matplotlib.__version__, "figures_sha256": {str(p): sha256(p) for p in paths}, "test_loaded": False})
    print("Exported ViCorpReviews overview PNG/PDF")


if __name__ == "__main__":
    main()
