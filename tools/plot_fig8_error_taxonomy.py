import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "audits" / "jiis_revision_20261218" / "ct06_final_adjudicated_summary.json"
FIG_DIR = ROOT / "audits" / "jiis_revision_20261218" / "figures"
SRC_DIR = ROOT / "paper" / "JIIS_10844_20261222" / "source"

with open(SUMMARY_PATH, encoding="utf-8") as f:
    data = json.load(f)

CODE_LABELS = {
    "C1_Domain_Criticism_vs_Attack": "C1: Harsh criticism vs. attack",
    "C2_Sarcasm_Irony_Indirect": "C2: Sarcasm / indirect irony",
    "C3_Colloquial_Slang_Profanity_Shift": "C3: Colloquial slang / profanity",
    "C4_Boundary_OFF_vs_HATE": "C4: OFF vs. HATE boundary",
    "C5_Target_Org_vs_Individual": "C5: Org. vs. individual target",
    "C6_Context_Missing_Short_Text": "C6: Short / context-missing",
    "C7_Quotation_Counterspeech_Negation": "C7: Quotation / counterspeech",
    "C8_Guideline_Ontology_Ambiguity": "C8: Guideline ambiguity",
    "C9_Possible_Gold_Noise": "C9: Possible gold noise",
    "C10_Truncation_Or_Other": "C10: Benign OOD prose / teencode",
}

CODE_MACRO = {
    "C1_Domain_Criticism_vs_Attack": "M1",
    "C2_Sarcasm_Irony_Indirect": "M1",
    "C5_Target_Org_vs_Individual": "M1",
    "C8_Guideline_Ontology_Ambiguity": "M1",
    "C3_Colloquial_Slang_Profanity_Shift": "M2",
    "C4_Boundary_OFF_vs_HATE": "M2",
    "C6_Context_Missing_Short_Text": "M3",
    "C7_Quotation_Counterspeech_Negation": "M3",
    "C9_Possible_Gold_Noise": "M3",
    "C10_Truncation_Or_Other": "M3",
}

MACRO_COLORS = {
    "M1": "#1F5A8A",  # deep blue: Domain / Ontology / Style
    "M2": "#D95F02",  # vermilion: Lexical / Slang / Severity
    "M3": "#1B9E77",  # teal: Context / Noise / OOD prose
}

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

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65), dpi=300)

panels = [
    ("social_to_work", "(a) Social → Work (N = 586 error groups, n = 100)", 76),
    ("work_to_social", "(b) Work → Social (N = 1,030 error groups, n = 100)", 35),
]

for ax, (direction, title, xlim_max) in zip(axes, panels):
    by_code = data["directions"][direction]["post_adjudication_by_code"]
    items = [
        (code, info["weighted_pct"], info["raw_n"])
        for code, info in by_code.items()
        if info["raw_n"] > 0
    ]
    items.sort(key=lambda x: (x[1], x[2]))

    labels = [CODE_LABELS[c] for c, _, _ in items]
    pcts = [p for _, p, _ in items]
    ns = [n for _, _, n in items]
    colors = [MACRO_COLORS[CODE_MACRO[c]] for c, _, _ in items]

    y = np.arange(len(items))
    bars = ax.barh(y, pcts, height=0.66, color=colors, edgecolor="#222222", linewidth=0.45)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, xlim_max)
    ax.set_xlabel("Weighted error population share (%)")
    ax.set_title(title, fontweight="normal", loc="left", pad=6)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#888888")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, pct, n_raw in zip(bars, pcts, ns):
        ax.text(
            bar.get_width() + xlim_max * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.1f}% (n={n_raw})",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#111111",
        )

legend_handles = [
    mpatches.Patch(facecolor=MACRO_COLORS["M1"], edgecolor="#222222", linewidth=0.45,
                   label="M1: Domain, ontology & pragmatic style (74.5% S→W | 15.5% W→S)"),
    mpatches.Patch(facecolor=MACRO_COLORS["M2"], edgecolor="#222222", linewidth=0.45,
                   label="M2: Lexical slang & severity boundary (20.5% S→W | 28.9% W→S)"),
    mpatches.Patch(facecolor=MACRO_COLORS["M3"], edgecolor="#222222", linewidth=0.45,
                   label="M3: Context, noise & benign OOD prose (5.0% S→W | 55.6% W→S)"),
]

fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=1,
    frameon=False,
    fontsize=7.8,
)

fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.85], w_pad=2.4)

FIG_DIR.mkdir(parents=True, exist_ok=True)
SRC_DIR.mkdir(parents=True, exist_ok=True)

pdf_out = FIG_DIR / "fig8_error_taxonomy_ct06.pdf"
png_out = FIG_DIR / "fig8_error_taxonomy_ct06.png"
fig.savefig(pdf_out, bbox_inches="tight")
fig.savefig(png_out, dpi=300, bbox_inches="tight")
fig.savefig(SRC_DIR / "Fig8.pdf", bbox_inches="tight")
print("Saved:", pdf_out, png_out, SRC_DIR / "Fig8.pdf")
