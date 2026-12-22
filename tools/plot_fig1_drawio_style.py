"""Generate Fig. 1 in clean, understated draw.io academic flowchart style.

Addresses all requirements:
- Full 5-stage study pipeline + zoomed Stage 5 calibrated two-stage inference (Co Thu G27).
- Clean draw.io visual aesthetic matching PAC_two_stage_cascade.drawio.png (white/soft pastel
  fills, thin matching borders, orthogonal right-angle arrows, diamond decision node, NO dark
  rainbow header bars).
- Single shared Stage 1 temperature scaling (T1) box (no duplicate T1 boxes).
- Solid connectors everywhere (no dashed lines).
- Non-gray Final prediction box (clean soft sky-blue).
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "audits" / "jiis_revision_20261218" / "figures"
SRC_DIR = ROOT / "paper" / "JIIS_10844_20261222" / "source"
PAPER_FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Classic draw.io muted academic palette (exact hexes from diagrams.net standard palette)
C_BLUE_F, C_BLUE_E = "#DAE8FC", "#6C8EBF"
C_AMBER_F, C_AMBER_E = "#FFF2CC", "#D6B656"
C_GREEN_F, C_GREEN_E = "#D5E8D4", "#82B366"
C_PEACH_F, C_PEACH_E = "#FFE6CC", "#D79B00"
C_LILAC_F, C_LILAC_E = "#E1D5E7", "#9673A6"
C_TEAL_F, C_TEAL_E = "#E0F2F1", "#2E7D6F"
C_WHITE_F, C_WHITE_E = "#FFFFFF", "#3A3A3A"
C_LINE = "#2F3640"


def draw_box(ax, x, y, w, h, title, lines=None, fc="#FFFFFF", ec="#333333",
             rounding=0.08, title_fs=7.9, body_fs=6.8, lw=1.05, title_bold=True):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    if not lines:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center",
            fontsize=title_fs, fontweight="bold" if title_bold else "normal",
            color="#1A1A1A", linespacing=1.25, zorder=4
        )
    else:
        # Clean horizontal hairline divider inside box (subtle draw.io card look, NO dark fill)
        header_h = h * 0.28
        div_y = y + h - header_h
        ax.plot([x + 0.06, x + w - 0.06], [div_y, div_y], color=ec, lw=0.65, alpha=0.75, zorder=4)
        ax.text(
            x + w / 2, y + h - header_h / 2, title,
            ha="center", va="center",
            fontsize=title_fs, fontweight="bold" if title_bold else "normal",
            color="#1A1A1A", zorder=4
        )
        body_y_top = div_y - 0.09
        body_y_bot = y + 0.08
        n = len(lines)
        for idx, txt in enumerate(lines):
            ty = body_y_top - (idx + 0.5) * (body_y_top - body_y_bot) / n
            ax.text(
                x + 0.09, ty, txt,
                ha="left", va="center",
                fontsize=body_fs, color="#222222", zorder=4
            )


def draw_diamond(ax, cx, cy, hw, hh, text, fc="#FFFFFF", ec="#2F3640", fs=7.0):
    pts = [(cx, cy + hh), (cx + hw, cy), (cx, cy - hh), (cx - hw, cy)]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color="#1A1A1A", linespacing=1.18, zorder=4)


def ortho_arrow(ax, pts, lw=1.05, color=C_LINE):
    """Draw a clean orthogonal polyline ending with a crisp filled arrowhead."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_joinstyle="miter", zorder=2)
    x0, y0 = pts[-2]
    x1, y1 = pts[-1]
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=10),
        zorder=2
    )


def build_figure():
    fig, ax = plt.subplots(figsize=(11.4, 5.15), dpi=300)
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 5.15)
    ax.axis("off")

    # =========================================================================
    # TOP TIER: 5-Stage End-to-End Study Pipeline (y = 3.35 .. 4.82)
    # =========================================================================
    ax.text(0.15, 4.98, "(a) End-to-end empirical pipeline across six Vietnamese moderation corpora",
            ha="left", va="center", fontsize=8.6, fontweight="normal", color="#1A1A1A")

    stages = [
        ("1. Lineage Audit", C_BLUE_F, C_BLUE_E, [
            "6 corpora (71,905 keys)",
            "Exact NFC + 5-gram ≥ 0.90",
            "Cross-layer label κ",
        ]),
        ("2. Protected Splits", C_GREEN_F, C_GREEN_E, [
            "Priority: TEST > DEV > TRN",
            "ViHSD 17,187 | Work 16,913",
            "256-tok guard (0% overlap)",
        ]),
        ("3. Matched Transfer", C_LILAC_F, C_LILAC_E, [
            "5 paired seeds, 256 tokens",
            "PAC, Linear, ViSoB., XLM-R",
            "Social ↔ Work + few-shot",
        ]),
        ("4. Error & Shift Audit", C_AMBER_F, C_AMBER_E, [
            "3×3 matrix, E₃ = F + D + S",
            "Oracle prior, BBSE & EM",
            "2-coder 200 errors (κ=.596)",
        ]),
        ("5. Selective Routing", C_PEACH_F, C_PEACH_E, [
            "5-fold OOF dev T, τ",
            "Soft fusion vs. hard rep.",
            "In-domain & shift + latency",
        ]),
    ]

    sx0 = 0.15
    sw = 2.04
    sgap = 0.225
    sy = 3.40
    sh = 1.38
    stage_boxes = []
    for i, (title, fc, ec, bullets) in enumerate(stages):
        x = sx0 + i * (sw + sgap)
        draw_box(ax, x, sy, sw, sh, title, bullets, fc=fc, ec=ec, rounding=0.07, title_fs=7.6, body_fs=6.55)
        stage_boxes.append((x, sy, sw, sh))
        if i > 0:
            prev_x = sx0 + (i - 1) * (sw + sgap) + sw
            ortho_arrow(ax, [(prev_x, sy + sh / 2), (x, sy + sh / 2)])

    # =========================================================================
    # BOTTOM TIER: Zoomed Flowchart of Stage 5 (draw.io style matching original)
    # =========================================================================
    panel_x, panel_y, panel_w, panel_h = 0.15, 0.14, 11.10, 2.86
    panel = FancyBboxPatch(
        (panel_x, panel_y), panel_w, panel_h,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        facecolor="#FCFDFE", edgecolor="#B0BEC5", linewidth=0.95, zorder=1
    )
    ax.add_patch(panel)

    # Solid connector linking Stage 5 top box down to zoomed Stage 5 panel
    s5x, s5y, s5w, s5h = stage_boxes[4]
    ortho_arrow(ax, [(s5x + s5w / 2, s5y), (s5x + s5w / 2, panel_y + panel_h)])

    ax.text(panel_x + 0.16, panel_y + panel_h - 0.19,
            "(b) Stage 5 detail: Fully calibrated two-stage selective inference (single shared T₁, solid routing paths)",
            ha="left", va="center", fontsize=8.3, fontweight="normal", color="#1A1A1A", zorder=4)

    # Coordinates inside bottom tier (y from 0.25 to 2.68)
    y_main = 1.68     # centerline of Stage 1 -> T1 -> Diamond -> Soft fusion -> Final
    y_low = 0.72      # centerline of Stage 2 -> T2

    # 1. Input raw text
    b_in = (0.32, y_main - 0.30, 1.25, 0.60)
    draw_box(ax, *b_in, "Raw Vietnamese\ncomment x", fc=C_WHITE_F, ec=C_WHITE_E, rounding=0.04, title_fs=7.1, title_bold=False)

    # 2. Pre-processing & tokenization (Stage 1)
    b_tok = (1.84, y_main - 0.30, 1.28, 0.60)
    draw_box(ax, *b_tok, "PyVi word seg.\n& tokenization", fc=C_BLUE_F, ec=C_BLUE_E, rounding=0.07, title_fs=7.0, title_bold=False)

    # 3. Stage 1 Encoder
    b_s1 = (3.38, y_main - 0.34, 1.52, 0.68)
    draw_box(ax, *b_s1, "Stage 1 (135M)\nPhoBERT\n(PAC or Linear)", fc=C_AMBER_F, ec=C_AMBER_E, rounding=0.07, title_fs=7.0, title_bold=True)

    # 4. SINGLE shared Stage 1 Temperature Scaling (T1) — merges the 2 duplicate boxes!
    b_t1 = (5.18, y_main - 0.34, 1.38, 0.68)
    draw_box(ax, *b_t1, "Stage 1 temp.\nscaling (T₁)\n(single shared)", fc=C_GREEN_F, ec=C_GREEN_E, rounding=0.07, title_fs=6.9, title_bold=False)

    # 5. Uncertainty Gate Diamond
    dcx, dcy, dhw, dhh = 7.30, y_main, 0.56, 0.44
    draw_diamond(ax, dcx, dcy, dhw, dhh, "H(p₁) ≥ τ?\n(raw entropy)", fc="#FFFFFF", ec=C_LINE, fs=6.6)

    # 6. Stage 2 Encoder (below)
    b_s2 = (5.05, y_low - 0.32, 1.62, 0.64)
    draw_box(ax, *b_s2, "Stage 2 (560M)\nXLM-R-large\n(raw tokenization)", fc=C_PEACH_F, ec=C_PEACH_E, rounding=0.07, title_fs=6.9, title_bold=True)

    # 7. Stage 2 Temperature Scaling (T2)
    b_t2 = (6.95, y_low - 0.32, 1.26, 0.64)
    draw_box(ax, *b_t2, "Stage 2 temp.\nscaling (T₂)", fc=C_GREEN_F, ec=C_GREEN_E, rounding=0.07, title_fs=6.9, title_bold=False)

    # 8. Calibrated Fusion / Replacement
    b_fus = (8.46, y_main - 0.34, 1.30, 0.68)
    draw_box(ax, *b_fus, "Calibrated fusion\nSoft: (c₁+c₂)/2\n(or Hard: c₂)", fc="#FFF9C4", ec="#C9A227", rounding=0.07, title_fs=6.85, title_bold=False)

    # 9. Final Prediction (clean soft teal — NO gray!)
    b_out = (10.00, y_main - 0.34, 1.12, 0.68)
    draw_box(ax, *b_out, "Final label\nCLEAN /\nOFF / HATE", fc=C_TEAL_F, ec=C_TEAL_E, rounding=0.07, title_fs=7.0, title_bold=True)

    # --- SOLID ORTHOGONAL ARROWS (ZERO dashed lines!) ---
    # Raw -> PyVi -> Stage 1 -> Shared T1 -> Diamond
    ortho_arrow(ax, [(b_in[0] + b_in[2], y_main), (b_tok[0], y_main)])
    ortho_arrow(ax, [(b_tok[0] + b_tok[2], y_main), (b_s1[0], y_main)])
    ortho_arrow(ax, [(b_s1[0] + b_s1[2], y_main), (b_t1[0], y_main)])
    ax.text((b_s1[0] + b_s1[2] + b_t1[0]) / 2, y_main + 0.12, "p₁", ha="center", va="bottom", fontsize=6.8, color="#222222")
    ortho_arrow(ax, [(b_t1[0] + b_t1[2], y_main), (dcx - dhw, y_main)])
    ax.text((b_t1[0] + b_t1[2] + dcx - dhw) / 2, y_main + 0.12, "c₁", ha="center", va="bottom", fontsize=6.8, color="#222222")

    # Fast path (No): Diamond top -> straight across upper lane -> Final label top
    y_fast = 2.42
    ortho_arrow(ax, [(dcx, dcy + dhh), (dcx, y_fast), (b_out[0] + b_out[2] / 2, y_fast), (b_out[0] + b_out[2] / 2, b_out[1] + b_out[3])])
    ax.text(dcx + 0.08, y_fast + 0.06, "No: keep calibrated Stage-1 distribution c₁", ha="left", va="bottom", fontsize=6.8, color="#1F4E5F")

    # Escalation path (Yes) -> pass c1 right to Calibrated fusion
    ortho_arrow(ax, [(dcx + dhw, y_main), (b_fus[0], y_main)])
    ax.text((dcx + dhw + b_fus[0]) / 2, y_main + 0.10, "Yes: c₁", ha="center", va="bottom", fontsize=6.7, color="#222222")

    # Escalation trigger (Yes) -> Diamond bottom -> Stage 2 top-right
    y_trig = 1.11
    ortho_arrow(ax, [(dcx, dcy - dhh), (dcx, y_trig), (b_s2[0] + b_s2[2] * 0.72, y_trig), (b_s2[0] + b_s2[2] * 0.72, b_s2[1] + b_s2[3])])
    ax.text(dcx - 0.16, y_trig + 0.05, "Yes: invoke Stage 2", ha="right", va="bottom", fontsize=6.5, color="#7A3E00")

    # Raw text -> SOLID orthogonal path along bottom to Stage 2 left
    ortho_arrow(ax, [(b_in[0] + b_in[2] / 2, b_in[1]), (b_in[0] + b_in[2] / 2, y_low), (b_s2[0], y_low)])
    ax.text(2.85, y_low + 0.07, "raw text x (independent XLM-R tokenization)", ha="center", va="bottom", fontsize=6.7, color="#333333")

    # Stage 2 -> T2 -> up into Calibrated fusion bottom
    ortho_arrow(ax, [(b_s2[0] + b_s2[2], y_low), (b_t2[0], y_low)])
    ax.text((b_s2[0] + b_s2[2] + b_t2[0]) / 2, y_low + 0.09, "p₂", ha="center", va="bottom", fontsize=6.8, color="#222222")
    ortho_arrow(ax, [(b_t2[0] + b_t2[2], y_low), (b_fus[0] + b_fus[2] / 2, y_low), (b_fus[0] + b_fus[2] / 2, b_fus[1])])
    ax.text(b_fus[0] + b_fus[2] / 2 + 0.08, (y_low + b_fus[1]) / 2, "c₂", ha="left", va="center", fontsize=6.8, color="#222222")

    # Calibrated fusion -> Final label
    ortho_arrow(ax, [(b_fus[0] + b_fus[2], y_main), (b_out[0], y_main)])

    fig.tight_layout(pad=0.15)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

    for out in (FIG_DIR / "fig1_study_pipeline.pdf", SRC_DIR / "Fig1.pdf", PAPER_FIG_DIR / "JIIS_study_pipeline_and_cascade.pdf"):
        fig.savefig(out, bbox_inches="tight")
    for out in (FIG_DIR / "fig1_study_pipeline.png", PAPER_FIG_DIR / "JIIS_study_pipeline_and_cascade.png"):
        fig.savefig(out, dpi=300, bbox_inches="tight")
    print("Saved draw.io-style Fig1 PDF & PNG cleanly.")


if __name__ == "__main__":
    build_figure()
