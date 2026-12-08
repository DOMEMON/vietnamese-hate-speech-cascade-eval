# Evaluating Vietnamese Hate and Offensive Speech Detection: Cross-Corpus Overlap, Label Transfer, and Two-Stage Inference

Official code, evaluation protocols, reproducible unit tests, aggregate audit results, and manuscript source accompanying our journal submission to *Language Resources and Evaluation* (Springer Nature).

**Authors:** Hoan Bui ([ORCID: 0009-0006-4501-6470](https://orcid.org/0009-0006-4501-6470)) and Nhat-Tung Le\* ([ORCID: 0000-0002-7210-3426](https://orcid.org/0000-0002-7210-3426)), FPT University, Ho Chi Minh City, Vietnam.  
*Builds upon and extends* **PAC-HateDet** (ETECOM 2026, [DOI: 10.1109/ETECOM71863.2026.11811247](https://doi.org/10.1109/ETECOM71863.2026.11811247)).

---

## Overview

This repository provides the full auditing, modeling, calibration, latency-benchmarking, and verification pipeline used to investigate three core evaluation questions for Vietnamese hate and offensive speech detection:

1. **Directional Cross-Split Text Overlap (`ViHSD`, `ViTHSD`, `ViHOS`):**  
   Quantifies exact normalized-text overlap across official splits (`1,546 / 1,800 = 85.9%` of `ViTHSD TEST` matches `ViHSD TRAIN`; `970` rows of `ViTHSD TRAIN` match `ViHSD TEST`; plus `137 / 62 / 97` internal cross-split matches inside `ViTHSD`) and constructs guarded training views (`16,913` guarded `ViCorpReviews` training rows with `53` deterministic exclusions).
2. **Cross-Corpus Label Transfer & Matched Auxiliary Controls:**  
   Evaluates bidirectional transfer between social-media comments (`ViHSD`) and workplace reviews (`ViCorpReviews`), showing that binary harmfulness transfers moderately (`0.7100` Macro-F1) while the `OFFENSIVE` class collapses (`0.1849` F1). Evaluates 18 matched checkpoints (`Main`, `+Target`, `+Span`, `+Both`, `Permuted targets`, `Randomized spans`) on `SEAHateCheck-vi` (`3,165` quality-filtered functional cases across 22 functions).
3. **Calibrated Two-Stage Selective Cascades & Hardware Latency:**  
   Compares online fixed-threshold entropy routing (`PhoBERT-base + Linear` $\rightarrow$ `XLM-R-large`) against single-encoder baselines (`PhoBERT-linear`, `Adapted PAC`, `Distilled student`, `XLM-R-large`) and full ensembling under matched development-fitted temperature scaling ($T_1, T_2$), paired cluster bootstrap 95% CIs (`5,000` replicates across 3 paired seeds `42, 2024, 3407`), measured end-to-end latency on RTX 5060 Ti (batched & streaming `batch_size=1`), and selective abstention (`AURC` and per-seed mask overlap).

---

## Key Verified Results Summary

### 1. Directional Cross-Split Overlap (`Table 2`)
| ViTHSD Query | ViHSD Train | ViHSD Dev | ViHSD Test | ViHOS Train | ViHOS Dev | ViHOS Test |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** ($n = 7{,}000$) | 5,929 | 445 | **970** | 4,486 | 537 | 559 |
| **Test** ($n = 1{,}800$) | **1,546** (85.9%) | 98 | 246 | **1,177** (65.4%) | 137 | 125 |

### 2. Calibration-Controlled Workplace Comparison (`ViCorpReviews TEST`, 2,122 rows, 3 Paired Seeds — `Table 5`)
All systems use development-fitted scalar temperatures ($T_1, T_2$).

| System | Stage-2 Calls (%) | Macro-F1 (Mean $\pm$ SD) | OFF F1 | ECE-15 | Brier | NLL |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| PhoBERT linear | 0.0 | $0.7614 \pm 0.0036$ | 0.5794 | 0.0451 | 0.2255 | 0.3972 |
| Adapted PAC | 0.0 | $0.7692 \pm 0.0019$ | 0.6025 | **0.0249** | 0.2232 | 0.3880 |
| Distilled student | 0.0 | $0.7619 \pm 0.0033$ | 0.5770 | 0.0437 | 0.2243 | 0.3962 |
| XLM-R-large | 100.0 | $0.7773 \pm 0.0074$ | 0.6093 | 0.0461 | 0.2238 | 0.4066 |
| Random soft 20 | 19.9 | $0.7664 \pm 0.0044$ | 0.5874 | 0.0417 | 0.2224 | 0.3930 |
| Entropy hard 20 | 19.9 | $0.7792 \pm 0.0104$ | 0.6067 | 0.0499 | 0.2220 | 0.3973 |
| Entropy soft 10 | 9.7 | $0.7726 \pm 0.0082$ | 0.5957 | 0.0422 | 0.2209 | 0.3905 |
| **Entropy soft 20** | **19.9** | **$0.7766 \pm 0.0065$** | **0.6025** | **0.0394** | **0.2153** | **0.3831** |
| **Entropy soft 30** | **30.0** | **$0.7794 \pm 0.0023$** | **0.6083** | **0.0331** | **0.2111** | **0.3765** |
| Full average | 100.0 | $0.7789 \pm 0.0021$ | 0.6064 | 0.0391 | **0.2086** | **0.3746** |

- **Soft Fusion vs. Hard Replacement (`20%` identical routed rows & temperatures):** `dMacro-F1 = -0.0026` (`95% CI [-0.0091, +0.0037]`, unresolved), while Soft Fusion consistently improves probability scores: `dECE-15 = -0.0105` (`[-0.0144, -0.0018]`), `dBrier = -0.0066` (`[-0.0104, -0.0028]`), `dNLL = -0.0143` (`[-0.0211, -0.0075]`).
- **End-to-End Hardware Latency (`RTX 5060 Ti`):** Batched throughput (`2,122` rows) improves from `12.82 ms/row` (Full Ensemble) to **`5.54 ms/row`** (Cascade `20%`, `2.31x` speedup). Streaming (`batch_size=1`, `500` rows): mean `22.92 ms` (vs. `31.23 ms` XLM-R, `49.12 ms` Ensemble), median `17.50 ms`, tail **`p95 = 50.52 ms`** (higher than standalone XLM-R `39.06 ms` due to sequential two-stage execution on escalated requests).

---

## Repository Structure

```text
.
├── src/                                  # Core modeling, preprocessing, training, calibration & cascade modules
├── tools/                                # Reproducible audit, training, latency & evaluation scripts
├── configs/                              # Frozen JSON experiment and evaluation configurations
├── tests/                                # 286 CPU unit tests covering alignment, audits, calibration & cascades
├── protocols/                            # Pre-specified and post-hoc experimental protocols (Protocols 01–20)
├── audits/                               # Locked aggregate evaluation exports (NO raw comment text)
│   ├── vithsd_integrity_report.md        # Cross-split overlap & integrity report (ViHSD/ViTHSD/ViHOS)
│   ├── exact_overlap.csv                 # Directional exact normalized overlap counts
│   ├── dataset_audit.json                # Aggregate corpus integrity metadata
│   ├── source_manifest.json              # Source file SHA-256 manifest
│   ├── calibrated_cascade_analysis_20261123/       # Protocol 18 multi-corpus confirmation
│   ├── cascade_online_e2e_v2_20261123/             # Protocol 19 V2 online routing, latency & 18-ckpt aux controls
│   ├── calibration_controlled_cascade_v3_20261123/ # Protocol 20 V3 2x2 calibration-controlled factorial & abstention
│   └── escalation_abstention_mask_overlap_20261124/# Per-seed escalation vs. abstention mask overlap audit
├── docs/research/                        # Detailed verification reports for Protocols 18, 19 V2, and 20 V3
├── paper/                                # Manuscript source (Springer Nature sn-jnl), compiled PDF & Online Resource 1
│   ├── journal.pdf                       # Compiled 20-page manuscript PDF (LRE format)
│   ├── main.tex                          # LaTeX source (sn-jnl, sn-apa)
│   ├── journal_references.bib            # Verified 30-entry BibTeX bibliography
│   ├── figures/                          # Vector figures (Fig1.pdf, Fig1.drawio, Fig2.pdf, Fig3.pdf)
│   ├── make_result_figures.py            # Reproduces Fig2.pdf and Fig3.pdf directly from aggregate CSV/JSON files
│   ├── supplement/                       # Online Resource 1 aggregate CSVs/JSONs (no raw text)
│   └── LRE_Cover_Letter.txt              # Draft cover letter for LRE editorial submission
├── requirements-audit.txt
└── requirements-pilot.txt
```

---

## Quick Verification

### 1. Run the Full Unit Test Suite (286 tests)
```bash
python -m unittest discover -s tests -q
```

### 2. Regenerate Result Figures (`Fig2.pdf` & `Fig3.pdf`) from Aggregate Audits
Requires `numpy` and `matplotlib`:
```bash
python paper/make_result_figures.py
```

---

## Data Access, Licensing, and Privacy Notice

**No raw text from any third-party dataset and no trained model checkpoints are redistributed in this repository.** All CSV, JSON, and Excel files under `audits/` and `paper/supplement/` contain strictly aggregate counts, metrics, SHA-256 hashes, and anonymized summaries.

To reproduce end-to-end training from scratch, please obtain each dataset directly from its official maintainers under their respective access terms:
- **ViHSD:** [uitnlp/vihsd](https://huggingface.co/datasets/uitnlp/vihsd) (Luu et al., 2021)
- **ViHOS:** [phusroyal/ViHOS](https://huggingface.co/datasets/phusroyal/ViHOS) (Hoang et al., 2023)
- **ViTHSD:** [sonlam1102/vithsd](https://huggingface.co/datasets/sonlam1102/vithsd) (Vo et al., 2025)
- **ViCorpReviews:** [khanhlonguit/ViCorpReviews](https://github.com/khanhlonguit/ViCorpReviews) (Ho-Vuong et al., 2026 — restricted access; request directly from maintainers)
- **ViCTSD:** [tarudesu/ViCTSD](https://github.com/tarudesu/ViCTSD) (Nguyen et al., 2021)
- **SEAHateCheck:** [Social-AI-Studio/SEAHateCheck](https://github.com/Social-AI-Studio/SEAHateCheck) (Ng et al., 2026)

---

## Citation

If you use the audit methodology or evaluation suite in your research, please cite the preceding conference paper and this evaluation study once published:

```bibtex
@inproceedings{bui2026pachatedet,
  author    = {Bui, Hoan and Le, Nhat-Tung},
  title     = {{PAC-HateDet}: A Hybrid {PhoBERT-Attention} Pooling-{CNN} Architecture for {Vietnamese} Hate Speech Detection},
  booktitle = {2026 International Conference on Emerging Trends in Engineering and Computing (ETECOM)},
  pages     = {944--949},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/ETECOM71863.2026.11811247}
}
```
