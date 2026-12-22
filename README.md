# Benchmark Overlap, Asymmetric Cross-Domain Label Transfer, and Calibrated Selective Inference in Vietnamese Hate and Offensive Speech Detection

Research code, protocols, reproducible figure scripts, and aggregate evidence accompanying our journal manuscript submitted to *Journal of Intelligent Information Systems* (Springer Nature, JIIS `10844`).

* **Current JIIS manuscript (2026-12-22, 25 pages, `sn-jnl`):** [JIIS_Review.pdf](paper/JIIS_10844_20261222/JIIS_Review.pdf), [LaTeX source](paper/JIIS_10844_20261222/source/main.tex), [Overleaf/SNAPP archive](paper/JIIS_10844_20261222/JIIS_LaTeX.zip), and [Online Resource 1 archive](paper/JIIS_10844_20261222/ESM_1.zip).
* **Prior development snapshot (2026-12-17, 5-seed DEV):** [Journal_Review.pdf](paper/review_20261217/Journal_Review.pdf) and [supplement](paper/review_20261217/supplement/).
* **Earlier baseline snapshot (2026-12-08, 3-seed):** [paper/journal.pdf](paper/journal.pdf) and [paper/supplement](paper/supplement/).
* **Preceding conference paper:** [PAC-HateDet (ETECOM 2026)](https://doi.org/10.1109/ETECOM71863.2026.11811247) introduces a single-encoder classifier on ViHSD; this journal study extends the work across three axes: six-corpus lineage auditing and quantitative leakage measurement, matched multi-architecture bidirectional transfer with label-shift diagnostics and dual-coder error analysis, and out-of-fold calibrated selective inference evaluated both in-domain and under domain shift.

## Headline Empirical Findings

Five-fold group out-of-fold (OOF) **development** validation and a locked five-seed **official test** evaluation (`Work TEST`: 2,122 reviews; `Social TEST`: 5,702 filtered / 6,680 full comments) are reported transparently alongside prior 3-seed baseline exposure.

| Research Axis | Key Quantitative Result | Aggregate Evidence |
| --- | --- | --- |
| **1. Six-corpus lineage, label compatibility & DiD overlap** | Across 71,905 unique normalized keys, **85.9%** of ViTHSD test rows (1,546/1,800) and **87.2%** of ViHOS test rows (964/1,106) match released ViHSD train, whereas ViCorpReviews and SEAHateCheck-vi share **0** exact matches with ViHSD. Unfiltered overlap inflates ViTHSD 3-class Macro-F1 by **+0.0781** (binary **+0.0948**) under 3-seed difference-in-differences testing. On shared TRAIN+DEV keys, ViHSD--ViHOS binary agreement is `98.68%` ($\kappa=0.9732$), while ViHSD--ViTHSD 3-class agreement drops to `74.44%` ($\kappa=0.5901$). | [6x6 overlap CSV](audits/jiis_revision_20261218/ct03a_6x6_corpus_level.csv), [DiD impact](audits/jiis_revision_20261218/g04_overlap_impact.csv), [Label compatibility](audits/jiis_revision_20261218/ct03d_label_compatibility.json), [Fig. 2](audits/jiis_revision_20261218/figures/fig2_overlap_6x6_heatmap.png), [Fig. 3](audits/jiis_revision_20261218/figures/fig_g04_overlap_impact.png) |
| **2. Asymmetric transfer, label shift, few-shot & 200-error audit** | Across 4 matched architectures (`PAC`, `PhoBERT-Linear`, `ViSoBERT`, `XLM-R-large`) on locked 5-seed official test splits, Social→Work misses **75.7--80.3%** of offensive workplace reviews, while Work→Social flags **38.0--48.0%** of clean social comments (XLM-R-large worst at `48.0%`). Unsupervised BBSE and Saerens EM fail in both directions (`OFF F1 = 0.0000` on Social→Work; `FPR = 54.7--70.4%` on Work→Social), whereas **50 target labels** recover over `+0.10` Macro-F1. Dual-coder coding of 200 stratified errors (pre-adjudication $\kappa=0.5964$, Gwet's $\text{AC1}=0.6129$) attributes **67.6%** of missed workplace harm to harsh non-profane criticism and **71.6%** of social false alarms to benign out-of-domain prose, short fragments, and colloquial slang. | [Official TEST transfer](audits/jiis_revision_20261218/official_test_locked/tableB_bidirectional_transfer_official_test_5seed.csv), [Per-seed confusions](audits/jiis_revision_20261218/official_test_locked/official_test_confusion_by_seed.csv), [Label shift](audits/jiis_revision_20261218/official_test_locked/tableD_label_shift_official_test_5seed.csv), [Few-shot](audits/jiis_revision_20261218/ct05b_fewshot_curve.csv), [200-error taxonomy](audits/jiis_revision_20261218/ct06_final_error_taxonomy.csv) |
| **3. Calibrated selective inference & 5-seed P23 GPU latency** | On official Work test (dev-fitted $T, \tau$), `PAC Soft 20` reaches **0.7832 ± 0.0031** Macro-F1 (`+0.0146` over PAC alone, 95% CI `[0.0071, 0.0227]`), `0.6202` OFF F1, and lowest `ECE-15` (`0.0236`) at `20.2%` calls (`+6.47` net rescues per 100 calls). Soft averaging strictly beats hard replacement on ECE, Brier, and NLL on both 5-fold OOF dev and official test. Under 5-seed fully calibrated batch-1 RTX 5060 Ti timing (76,800 inferences, `0` parity mismatches), `PAC Soft 20` averages **27.7 ms** (p95 `55.9 ms`; `1.84x` faster than full fusion `51.0 ms`, trading `1.28x` mean / `2.13x` p95 latency and `5.1x` parameters against standalone PAC `21.6 ms`). Under Work→Social shift, calls surge to **45.1--45.9%** with net accuracy loss (`1.06--7.11` net errors added per 100 calls). | [Work TEST benchmark](audits/jiis_revision_20261218/official_test_locked/tableA_work_test_5seed_benchmark.csv), [OOF calibration](audits/jiis_revision_20261218/ct02_oof_calibration_work_dev.csv), [In-domain flips](audits/jiis_revision_20261218/official_test_locked/official_work_test_indomain_flips.json), [Shift cascade](audits/jiis_revision_20261218/official_test_locked/tableC_cascade_shift_official_test_5seed.csv), [5-seed P23 latency](audits/review_latency_20261214/p23_5seed_latency_summary.csv) |

## Verify the public release

Run from the repository root. **No downloads, GPU, model weights, datasets, or external Python packages** are needed for aggregate verification (tested with Python 3.11):

```sh
python tests/test_release_evidence.py -v
```

To regenerate the JIIS publication figures from aggregate CSV/JSON files in a fresh Python 3.11 environment:

```sh
python -m pip install -r requirements-figures.txt
python tools/plot_fig1_drawio_style.py
python tools/plot_jiis_locked_figs_1_2.py
python tools/plot_jiis_final_figs_3_to_7.py
python tools/plot_fig8_error_taxonomy.py
```

## Model tests and private-input verification

For the full algorithm, protocol, and unit test suite, install [PyTorch](https://pytorch.org/get-started/locally/) for your platform in a separate Python 3.11 environment (CPU suffices for public tests), then:

```sh
python -m pip install -r requirements-verification.txt
python -m unittest discover -s tests -q
```

To require integration checks on a workstation holding the underlying corpora and pinned models:

```powershell
$env:LRE_RESEARCH_ASSETS = "1"
python -m unittest discover -s tests -q
```

The research workstation used Python 3.11.9, PyTorch `2.12.0.dev20260408+cu128`, Transformers `5.8.1`, and an NVIDIA GeForce RTX 5060 Ti GPU.

## Data governance and reuse

**Zero corpus dumps, raw review texts, private annotation spreadsheets, per-review predictions, or trained checkpoints are distributed.** In particular, no verbatim text from the restricted `ViCorpReviews` (`congty.review`) corpus appears in this repository, the manuscript, or `ESM_1.zip`. Obtain source corpora directly under their official licenses:
- [ViHSD](https://huggingface.co/datasets/uitnlp/vihsd)
- [ViHOS](https://huggingface.co/datasets/phusroyal/ViHOS)
- [ViTHSD](https://huggingface.co/datasets/sonlam1102/vithsd)
- [ViCorpReviews (maintainer agreement required)](https://github.com/khanhlonguit/ViCorpReviews)
- [ViCTSD](https://github.com/tarudesu/ViCTSD)
- [SEAHateCheck](https://github.com/Social-AI-Studio/SEAHateCheck)

Cite [PAC-HateDet (ETECOM 2026)](https://doi.org/10.1109/ETECOM71863.2026.11811247) for the preceding single-encoder conference model; that DOI is not the DOI of this journal manuscript.
