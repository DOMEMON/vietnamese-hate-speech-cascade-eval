"""Generate locked JIIS publication figures (data 100% frozen, independent of GPU runs):
- Fig. 1: End-to-end horizontal research pipeline (G27: single T1, no pale gray, 20-second clarity).
- Fig. 2: Two-panel 6x6 directed overlap heatmap (G05/G28/G29: exact % + near-only, non-bold panel labels).
Outputs saved to paper/JIIS_revision_figures/ (vector PDF + 300-DPI PNG).
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "audits" / "jiis_revision_20261218"
FIG_DIR = AUDIT_DIR / "figures"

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


def draw_fig1_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 4.35))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # Clean Springer-safe high-contrast palette (NO pale gray boxes or gray dashed borders)
    stages = [
        {
            "x": 0.14, "w": 2.04, "color": "#1B4F72", "bg": "#EAF2F8",
            "tag": "Stage 1", "title": "Multi-Corpus Audit",
            "bullets": [
                ("6 Vietnamese resources", 0.30),
                ("• Exact (NFC-lower) 6×6", 0.30),
                ("• Near (5-gram LSH ≥0.90)", 0.30),
                ("• Cross-resource label κ", 0.22),
                ("  (ViHSD ↔ ViTHSD / ViHOS)", 0.30),
            ],
        },
        {
            "x": 2.54, "w": 2.04, "color": "#117864", "bg": "#E8F8F5",
            "tag": "Stage 2", "title": "Protected Splits",
            "bullets": [
                ("Order: TEST > DEV > TRAIN", 0.30),
                ("• ViHSD: 24,048 → 17,187", 0.30),
                ("• Work: 16,966 → 16,913", 0.30),
                ("• 256-tok collision guard", 0.30),
                ("• 0.0% actual test overlap", 0.30),
            ],
        },
        {
            "x": 4.94, "w": 2.08, "color": "#7D3C98", "bg": "#F5EEF8",
            "tag": "Stage 3", "title": "Bidirectional Transfer",
            "bullets": [
                ("Matched 256-tok, 5 seeds", 0.30),
                ("• Social ↔ Workplace", 0.30),
                ("• PAC, PhoBERT-Linear,", 0.22),
                ("  ViSoBERT, XLM-R-large", 0.30),
                ("• Few-shot (n=50/100/500)", 0.30),
            ],
        },
        {
            "x": 7.38, "w": 2.08, "color": "#B9770E", "bg": "#FEF9E7",
            "tag": "Stage 4", "title": "Error & Shift Diagnosis",
            "bullets": [
                ("3×3 matrix & E₃ = F+D+S", 0.30),
                ("• Prior-norm & Oracle", 0.30),
                ("• OOF BBSE & Saerens EM", 0.30),
                ("• Blind 2-coder taxonomy", 0.22),
                ("  (100 + 100 unique errors)", 0.30),
            ],
        },
        {
            "x": 9.82, "w": 2.04, "color": "#922B21", "bg": "#FDEDEC",
            "tag": "Stage 5", "title": "Calibrated Routing",
            "bullets": [
                ("Single Stage-1 scale (T₁)", 0.30),
                ("• Raw entropy gate (τ)", 0.30),
                ("• Stage-2 XLM-R scale (T₂)", 0.30),
                ("• Soft fusion vs hard rep.", 0.30),
                ("• In-domain & shift OOF", 0.30),
            ],
        },
    ]

    # Top main pipeline boxes
    y_bot, h = 1.50, 2.58
    for i, st in enumerate(stages):
        box = FancyBboxPatch(
            (st["x"], y_bot), st["w"], h,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=st["bg"], edgecolor=st["color"], linewidth=1.6,
        )
        ax.add_patch(box)
        hdr = FancyBboxPatch(
            (st["x"], y_bot + h - 0.56), st["w"], 0.56,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=st["color"], edgecolor=st["color"], linewidth=1.0,
        )
        ax.add_patch(hdr)
        ax.text(st["x"] + st["w"] / 2, y_bot + h - 0.19, st["tag"],
                color="white", fontsize=8.0, fontweight="bold", ha="center", va="center")
        ax.text(st["x"] + st["w"] / 2, y_bot + h - 0.42, st["title"],
                color="white", fontsize=8.8, fontweight="bold", ha="center", va="center")
        y_txt = y_bot + h - 0.78
        for b_txt, dy in st["bullets"]:
            ax.text(st["x"] + 0.08, y_txt, b_txt, color="#1C2833", fontsize=7.6, ha="left", va="top")
            y_txt -= dy

        if i < len(stages) - 1:
            x1 = st["x"] + st["w"] + 0.06
            x2 = stages[i + 1]["x"] - 0.06
            ym = y_bot + h / 2
            arr = FancyArrowPatch((x1, ym), (x2, ym), arrowstyle="-|>", mutation_scale=13,
                                  linewidth=1.8, color="#2C3E50")
            ax.add_patch(arr)

    # Bottom bar: compact Stage 5 internal routing detail (single shared T1, NO duplicate box, NO gray)
    y_sub, h_sub = 0.15, 0.98
    sub_frame = FancyBboxPatch(
        (0.14, y_sub), 11.72, h_sub,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        facecolor="#FFFFFF", edgecolor="#2C3E50", linewidth=1.2,
    )
    ax.add_patch(sub_frame)
    ax.text(0.30, y_sub + h_sub - 0.18, "Detail of Stage 5 (Fully Calibrated Conditional Inference — single shared Stage-1 scaling T₁, raw entropy gate τ):",
            fontsize=8.1, fontweight="bold", color="#1C2833", ha="left", va="center")

    nodes = [
        (0.30, 0.27, 1.52, 0.48, "#1B4F72", "#EAF2F8", "Input Text x\n(PyVi / Raw)"),
        (2.18, 0.27, 1.84, 0.48, "#117864", "#E8F8F5", "Stage-1 PhoBERT\nLogits z₁ & H(p₁)"),
        (4.38, 0.27, 1.62, 0.48, "#B9770E", "#FEF9E7", "Shared Scale T₁\np̃₁ = softmax(z₁/T₁)"),
        (6.36, 0.27, 1.56, 0.48, "#7D3C98", "#F5EEF8", "Gate: H(p₁) ≥ τ ?\nNo → keep p̃₁"),
        (8.28, 0.27, 1.66, 0.48, "#922B21", "#FDEDEC", "Yes: Stage-2 XLM-R\np̃₂ = softmax(z₂/T₂)"),
        (10.30, 0.27, 1.40, 0.48, "#1B4F72", "#D6EAF8", "Final Decision\nSoft ½(p̃₁+p̃₂) / Rep."),
    ]
    for idx, (nx, ny, nw, nh, ec, fc, lbl) in enumerate(nodes):
        b = FancyBboxPatch((nx, ny), nw, nh, boxstyle="round,pad=0.02,rounding_size=0.06",
                           facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(b)
        ax.text(nx + nw / 2, ny + nh / 2, lbl, fontsize=7.4, color="#17202A", ha="center", va="center")
        if idx < len(nodes) - 1:
            nx2 = nodes[idx + 1][0]
            arr = FancyArrowPatch((nx + nw + 0.04, ny + nh / 2), (nx2 - 0.04, ny + nh / 2),
                                  arrowstyle="-|>", mutation_scale=11, linewidth=1.3, color="#2C3E50")
            ax.add_patch(arr)

    conn = FancyArrowPatch((10.84, y_bot - 0.04), (10.84, y_sub + h_sub + 0.04),
                           arrowstyle="-|>", mutation_scale=12, linewidth=1.4, color="#922B21")
    ax.add_patch(conn)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_study_pipeline.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig1_study_pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig1_study_pipeline.pdf/.png", flush=True)


def draw_fig2_overlap_heatmap() -> None:
    corpora = ["ViHSD", "ViTHSD", "ViHOS", "ViCorpReviews", "ViCTSD", "SEAHateCheck"]
    short_lbls = ["ViHSD\n(33,400)", "ViTHSD\n(10,001)", "ViHOS\n(11,056)", "ViCorpRev.\n(21,208)", "ViCTSD\n(10,000)", "SEAHateCh.\n(10,319)"]
    col_lbls = ["ViHSD", "ViTHSD", "ViHOS", "ViCorpRev.", "ViCTSD", "SEAHateCh."]

    idx = {c: i for i, c in enumerate(corpora)}
    exact_pct = np.zeros((6, 6))
    exact_rows = np.zeros((6, 6), dtype=int)
    near_pct = np.zeros((6, 6))
    near_rows = np.zeros((6, 6), dtype=int)

    with (AUDIT_DIR / "ct03a_6x6_corpus_level.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            i, j = idx[r["query_corpus"]], idx[r["reference_corpus"]]
            exact_pct[i, j] = float(r["exact_pct_total"])
            exact_rows[i, j] = int(r["exact_query_rows"])
            near_pct[i, j] = float(r["near_only_pct_total"])
            near_rows[i, j] = int(r["near_only_query_rows"])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"wspace": 0.46})

    def fmt_pct(val: float, cnt: int, tot: int) -> str:
        if cnt == 0:
            return "0"
        if cnt == tot:
            return f"100.0%\n({cnt:,})"
        if val >= 99.9:
            return f"{val:.2f}%\n({cnt:,})"
        if val >= 1.0:
            return f"{val:.1f}%\n({cnt:,})"
        if val < 0.01:
            return f"<0.01%\n({cnt})"
        return f"{val:.2f}%\n({cnt})"

    tot_rows = [33400, 10001, 11056, 21208, 10000, 10319]

    # Panel (a): Exact overlap % (solid warm-tinted diagonal with thick border — razor-sharp text!)
    ax = axes[0]
    plot_exact = exact_pct.copy()
    np.fill_diagonal(plot_exact, 0.0)
    im0 = ax.imshow(plot_exact, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(6):
        for j in range(6):
            val = exact_pct[i, j]
            cnt = exact_rows[i, j]
            if i == j:
                rect = mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#FDF2E9", edgecolor="#CA6F1E", linewidth=1.6, zorder=2)
                ax.add_patch(rect)
                txt = f"{val:.2f}%\n({cnt:,})"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.1, color="#7E5109", fontweight="bold", zorder=3)
            else:
                color = "white" if val >= 55 else ("#1C2833" if cnt > 0 else "#7F8C8D")
                txt = fmt_pct(val, cnt, tot_rows[i])
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.1, color=color, fontweight="bold" if val >= 10 else "normal")
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(col_lbls, rotation=28, ha="right")
    ax.set_yticklabels(short_lbls)
    ax.set_xlabel("Reference corpus")
    ax.set_ylabel("Query corpus (denominator)")
    ax.set_title("(a) Directed exact match (% of query rows; amber border = self-redundancy)", fontsize=8.3, fontweight="normal", pad=8)
    cb0 = fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)
    cb0.set_label("Exact overlap (%)", fontsize=7.8)

    # Panel (b): Near-only duplicates (Jaccard >= 0.90, non-exact)
    ax2 = axes[1]
    log_near = np.log1p(near_rows)
    plot_near = log_near.copy()
    np.fill_diagonal(plot_near, 0.0)
    im1 = ax2.imshow(plot_near, cmap="YlOrRd", vmin=0, vmax=max(1.0, plot_near.max()), aspect="auto")
    for i in range(6):
        for j in range(6):
            cnt = near_rows[i, j]
            pct = near_pct[i, j]
            if i == j:
                rect = mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#EBF5FB", edgecolor="#2E86C1", linewidth=1.5, zorder=2)
                ax2.add_patch(rect)
                txt = f"{cnt}\n({pct:.2f}%)" if cnt > 0 else "0"
                ax2.text(j, i, txt, ha="center", va="center", fontsize=7.1, color="#1B4F72", fontweight="bold" if cnt > 0 else "normal", zorder=3)
            else:
                color = "white" if plot_near[i, j] >= 0.65 * max(1.0, plot_near.max()) else ("#1C2833" if cnt > 0 else "#7F8C8D")
                pct_str = "<0.01%" if (cnt > 0 and pct < 0.01) else f"{pct:.2f}%"
                txt = f"{cnt}\n({pct_str})" if cnt > 0 else "0"
                ax2.text(j, i, txt, ha="center", va="center", fontsize=7.1, color=color, fontweight="bold" if cnt >= 10 else "normal")
    ax2.set_xticks(range(6))
    ax2.set_yticks(range(6))
    ax2.set_xticklabels(col_lbls, rotation=28, ha="right")
    ax2.set_yticklabels(col_lbls)
    ax2.set_xlabel("Reference corpus")
    ax2.set_title("(b) Near-only duplicates (Jaccard ≥ 0.90; blue border = within-corpus)", fontsize=8.3, fontweight="normal", pad=8)
    cb1 = fig.colorbar(im1, ax=ax2, fraction=0.046, pad=0.03)
    cb1.set_label("log(1 + cross near-only rows)", fontsize=7.8)

    for a in axes:
        a.set_xticks(np.arange(-0.5, 6, 1), minor=True)
        a.set_yticks(np.arange(-0.5, 6, 1), minor=True)
        a.grid(which="minor", color="#D5D8DC", linestyle="-", linewidth=0.6)
        a.tick_params(which="minor", bottom=False, left=False)

    fig.savefig(FIG_DIR / "fig2_overlap_6x6_heatmap.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG_DIR / "fig2_overlap_6x6_heatmap.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("Saved fig2_overlap_6x6_heatmap.pdf/.png", flush=True)


if __name__ == "__main__":
    draw_fig1_pipeline()
    draw_fig2_overlap_heatmap()
