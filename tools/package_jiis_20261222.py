import zipfile
import shutil
import subprocess
import tempfile
import os
from pathlib import Path
import fitz

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "paper" / "JIIS_10844_20261222"
SRC = BASE / "source"
AUD = ROOT / "audits" / "jiis_revision_20261218"
LAT = ROOT / "audits" / "review_latency_20261214"
DEV_SUP = ROOT / "paper" / "review_20261217" / "supplement"
TOOLS = ROOT / "tools"
TEXBIN = ROOT / "paper" / "JIIS_10844_20261217" / "build" / "TinyTeX" / "bin" / "windows"

# 1. Build clean JIIS_LaTeX.zip
latex_zip = BASE / "JIIS_LaTeX.zip"
latex_files = ["main.tex", "references.bib", "sn-jnl.cls", "sn-basic.bst"] + [f"Fig{i}.pdf" for i in range(1, 9)]
with zipfile.ZipFile(latex_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in latex_files:
        p = SRC / fn
        assert p.exists(), f"Missing {p}"
        zf.write(p, arcname=fn)
print(f"[OK] Built {latex_zip.name}: {latex_zip.stat().st_size:,} bytes ({len(latex_files)} files)")

# 2. Clean-room compile directly from JIIS_LaTeX.zip
env = os.environ.copy()
env["PATH"] = str(TEXBIN) + os.pathsep + env.get("PATH", "")
with tempfile.TemporaryDirectory(prefix="jiis_cleanroom_") as tmp:
    tmp_p = Path(tmp)
    with zipfile.ZipFile(latex_zip, "r") as zf:
        zf.extractall(tmp_p)
    last_stdout = ""
    for cmd in (
        [str(TEXBIN / "pdflatex.exe"), "-interaction=nonstopmode", "main.tex"],
        [str(TEXBIN / "bibtex.exe"), "main"],
        [str(TEXBIN / "pdflatex.exe"), "-interaction=nonstopmode", "main.tex"],
        [str(TEXBIN / "pdflatex.exe"), "-interaction=nonstopmode", "main.tex"],
    ):
        res = subprocess.run(cmd, cwd=tmp_p, env=env, capture_output=True)
        assert res.returncode == 0, f"Clean-room {cmd} failed:\n{res.stdout.decode('latin-1', errors='replace')[-800:]}"
        last_stdout = res.stdout.decode("latin-1", errors="replace")
    warnings = [ln for ln in last_stdout.splitlines() if any(k in ln for k in ("LaTeX Warning", "Overfull \\hbox", "Undefined control", "Missing character", "! "))]
    out_pdf = tmp_p / "main.pdf"
    assert out_pdf.exists()
    doc = fitz.open(out_pdf)
    n_pages = len(doc)
    doc.close()
    shutil.copy2(out_pdf, BASE / "JIIS_Review.pdf")
    shutil.copy2(out_pdf, SRC / "main.pdf")
    print(f"[OK] Clean-room compile from JIIS_LaTeX.zip succeeded! Pages={n_pages}, Warnings={len(warnings)}, Size={out_pdf.stat().st_size:,} bytes")
    for w in warnings:
        print("  WARN:", w)
    assert n_pages <= 25, f"Exceeded 25-page hard cap: {n_pages} pages!"

# 3. Build clean ESM_1.zip (STRICTLY ZERO verbatim ViCorpReviews text or private .xlsx/.docx files)
esm_zip = BASE / "ESM_1.zip"
esm_items = [
    (AUD / "ct03a_6x6_corpus_level.csv", "data/ct03a_6x6_corpus_level.csv"),
    (AUD / "ct03a_split_level_pairs.csv", "data/ct03a_split_level_pairs.csv"),
    (AUD / "ct03a_meta.json", "data/ct03a_meta.json"),
    (AUD / "g04_released_vs_actual_exposure.csv", "data/g04_released_vs_actual_exposure.csv"),
    (AUD / "g04_overlap_impact.csv", "data/g04_overlap_impact.csv"),
    (AUD / "ct03d_label_compatibility.json", "data/ct03d_label_compatibility.json"),
    (AUD / "ct00_table7_with_sd.csv", "data/ct00_table7_with_sd.csv"),
    (AUD / "ct00_verified_ledger.json", "data/ct00_verified_ledger.json"),
    (AUD / "ct02_oof_calibration_work_dev.csv", "data/ct02_oof_calibration_work_dev.csv"),
    (AUD / "ct04_prior_sensitivity.csv", "data/ct04_prior_sensitivity.csv"),
    (AUD / "ct05a_multibackbone_2way.csv", "data/ct05a_multibackbone_2way.csv"),
    (AUD / "ct05b_fewshot_curve.csv", "data/ct05b_fewshot_curve.csv"),
    (AUD / "ct06_final_error_taxonomy.csv", "data/ct06_final_error_taxonomy.csv"),
    (AUD / "ct06_final_bucket_breakdown.csv", "data/ct06_final_bucket_breakdown.csv"),
    (AUD / "ct06_final_adjudicated_summary.json", "data/ct06_final_adjudicated_summary.json"),
    (DEV_SUP / "confusion_by_seed.csv", "data/dev_confusion_by_seed.csv"),
    (AUD / "official_test_locked/official_work_test_indomain_flips.json", "data/official_test_locked/official_work_test_indomain_flips.json"),
    (LAT / "p23_5seed_latency_summary.csv", "data/p23_5seed_latency_summary.csv"),
    (LAT / "p23_5seed_latency_summary.json", "data/p23_5seed_latency_summary.json"),
    (AUD / "figures/figS1_reliability_diagram_test.pdf", "figures/FigS1_reliability_diagram_test.pdf"),
    (AUD / "figures/figS1_reliability_diagram_test.png", "figures/FigS1_reliability_diagram_test.png"),
    (TOOLS / "plot_fig1_drawio_style.py", "scripts/plot_fig1_drawio_style.py"),
    (TOOLS / "plot_fig8_error_taxonomy.py", "scripts/plot_fig8_error_taxonomy.py"),
]
for p in sorted((AUD / "official_test_locked").glob("*.csv")):
    esm_items.append((p, f"data/official_test_locked/{p.name}"))
for p in sorted(TOOLS.glob("plot_jiis*.py")):
    esm_items.append((p, f"scripts/{p.name}"))

readme = """# Online Resource 1 - Electronic Supplementary Material

Companion supplementary archive for *Benchmark Overlap, Asymmetric Cross-Domain Label Transfer, and Calibrated Selective Inference in Vietnamese Hate and Offensive Speech Detection* (submitted to *Journal of Intelligent Information Systems*).

## Data Governance Notice
This archive contains **only aggregate tables, per-seed confusion count matrices, summary statistics, GPU latency logs, reliability diagrams, and figure-reproduction scripts**. It contains **ZERO verbatim text or raw review rows from ViCorpReviews (`congty.review`)** and no private annotation spreadsheets.

## Contents
- `data/ct03a_6x6_corpus_level.csv`, `data/ct03a_split_level_pairs.csv`, `data/ct03a_meta.json`: Six-corpus directional exact and character 5-gram Jaccard (>=0.90) near-duplicate overlap audit.
- `data/g04_released_vs_actual_exposure.csv`, `data/g04_overlap_impact.csv`: Released vs. protected exposure across all 11 official splits and 3-seed DiD overlap inflation on ViTHSD DEV.
- `data/ct03d_label_compatibility.json`: Cross-resource label compatibility (ViHSD vs. ViHOS and ViHSD vs. ViTHSD) on shared consistent TRAIN+DEV keys.
- `data/ct00_verified_ledger.json`, `data/ct00_table7_with_sd.csv`: Verified filtering waterfall, historical 3-seed 0.445298 vs. 0.445301 audit, and 3-seed auxiliary target/span controls with SDs.
- `data/ct02_oof_calibration_work_dev.csv`, `data/ct04_prior_sensitivity.csv`, `data/ct05a_multibackbone_2way.csv`, `data/ct05b_fewshot_curve.csv`, `data/dev_confusion_by_seed.csv`: Five-fold OOF dev calibration, dev label-shift sensitivity, 4-architecture dev transfer, per-seed dev confusion counts, and few-shot curves.
- `data/official_test_locked/`: Locked 5-seed official TEST tables (`tableA`-`tableD`), raw per-seed 3x3 confusion counts (`official_test_confusion_by_seed.csv`), and in-domain Work TEST decision flip counts (`official_work_test_indomain_flips.json`).
- `data/p23_5seed_latency_summary.csv`, `data/p23_5seed_latency_summary.json`: Five-seed fully calibrated batch-1 RTX 5060 Ti latency benchmark across all 10 systems (512 rows x 3 passes x 5 seeds; 0 parity mismatches).
- `data/ct06_final_error_taxonomy.csv`, `data/ct06_final_bucket_breakdown.csv`, `data/ct06_final_adjudicated_summary.json`: 200-case independent dual-coder error analysis IAA and post-adjudication weighted shares across C1-C10.
- `figures/FigS1_reliability_diagram_test.pdf/.png`: Official Work TEST 5-seed reliability diagrams.
- `scripts/`: Figure-reproduction scripts operating exclusively on aggregate files.
"""

with zipfile.ZipFile(esm_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("README_ESM1.md", readme)
    for src_p, arc in esm_items:
        assert src_p.exists(), f"Missing ESM item: {src_p}"
        assert src_p.suffix.lower() not in (".xlsx", ".docx"), f"Blocked private file: {src_p}"
        zf.write(src_p, arcname=arc)

with zipfile.ZipFile(esm_zip, "r") as zf:
    names = zf.namelist()
    print(f"[OK] Built {esm_zip.name}: {esm_zip.stat().st_size:,} bytes ({len(names)} files)")
