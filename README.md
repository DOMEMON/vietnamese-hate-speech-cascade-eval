# Evaluating Vietnamese Hate and Offensive Speech Detection
**Benchmark Overlap and Cross-Domain Label Transfer**

Hoan Bui ([ORCID](https://orcid.org/0009-0006-4501-6470)) and Nhat-Tung Le ([ORCID](https://orcid.org/0000-0002-7210-3426)), FPT University, Ho Chi Minh City, Vietnam.

Research code, protocols, and aggregate evidence accompanying the journal manuscript.

* **Current review manuscript (2026-12-17, 5-seed DEV + earlier 3-seed TEST):** [Journal_Review.pdf](paper/review_20261217/Journal_Review.pdf), [LaTeX source](paper/review_20261217/source/main.tex), [Online Resource 1 archive](paper/review_20261217/ESM_1.zip), and [supplementary tables & plotting script](paper/review_20261217/supplement/).
* **Earlier baseline snapshot (2026-12-08, 3-seed):** [paper/journal.pdf](paper/journal.pdf), [architecture diagram](paper/figures/Fig1.pdf), and [paper/supplement](paper/supplement/).
* **Preceding conference paper:** [PAC-HateDet (ETECOM 2026)](https://doi.org/10.1109/ETECOM71863.2026.11811247) describes a single-encoder classifier on ViHSD; this journal study evaluates partition-level benchmark overlap, matched bidirectional cross-domain transfer, and conditional two-encoder inference.

## What the results establish

Five-seed **development** comparisons (Protocols [21/22](protocols/21_review_extension_v1_20261214.md) and [25](protocols/25_matched_bidirectional_pac_20261215.md)) are reported **separately** from the earlier three-seed **test** comparisons (Protocols [18](protocols/18_calibrated_cascade_and_multicorpus_v1_20261123.md)–[20](protocols/20_calibration_controlled_cascade_v3_20261123.md)). Neither additional seeds nor decision-rule updates convert previously examined test splits into a new independent holdout.

| Question | Finding and scope | Evidence |
| --- | --- | --- |
| Are the corpus splits independent? | ViHOS and ViTHSD already document reusing ViHSD comments. We quantify directional overlap, not a newly discovered origin: 1,546 of 1,800 ViTHSD test rows match ViHSD train (85.9%); 1,031 of 1,201 ViTHSD dev rows match ViHSD train; 970 ViTHSD train rows match ViHSD test (926 shared strings, 948 ViHSD test rows). These are query-row counts, not measured F1 inflation. | [Overlap audit](audits/vithsd_integrity_report.md), [directional counts](paper/review_20261217/supplement/exact_overlap.csv) |
| How do matched PAC classifiers fail under bidirectional transfer (5-seed DEV)? | Holding architecture, 256-token limit, loss normalization, and source-DEV checkpoint selection fixed across 5 paired seeds (Protocol 25, `test_loaded: false`), transfer reduces Macro-F1 on every seed in both directions: ViCorpReviews DEV drops from `0.7822 ± 0.0025` to `0.5233 ± 0.0140` (76.2% of OFFENSIVE reviews predicted CLEAN; +378.0 missed harmful reviews/seed), while ViHSD DEV drops from `0.6561 ± 0.0088` to `0.4457 ± 0.0094` (42.7% of CLEAN comments flagged harmful; +777.8 false alarms/seed). | [Matched transfer audit](audits/matched_pac_v1/dev_analysis.json), [per-seed confusion counts](paper/review_20261217/supplement/confusion_by_seed.csv), [Fig. 2](paper/review_20261217/source/figures/Fig2.pdf) |
| How do single encoders and calibrated cascades compare (5-seed DEV)? | On 2,120 ViCorpReviews DEV reviews (Protocols 21/22, `test_loaded: false`), 5-seed Macro-F1 is `0.7270 ± 0.0024` (ViSoBERT), `0.7818 ± 0.0046` (PhoBERT-linear), `0.7822 ± 0.0025` (PAC, lowest ECE-15 `0.0215`), `0.7848 ± 0.0051` (XLM-R-large), and `0.7885 ± 0.0082` (Linear + XLM-R soft routing at 20%). Against PAC alone, ΔMacro-F1 is `+0.0063` (SD `0.0106`, conditional 95% bootstrap interval `[−0.0030, +0.0155]`); all seven DEV intervals cross zero. | [5-seed DEV audit](audits/review_dev_5seeds_20261214/analysis.json), [paired contrasts](paper/review_20261217/supplement/dev_cascade_contrasts.csv), [Fig. 3](paper/review_20261217/source/figures/Fig3.pdf) |
| What did the earlier 3-seed TEST study show (Protocols 18–20)? | On 2,122 workplace test reviews, the fully calibrated soft cascade routed 19.9% to XLM-R-large (`0.7766 ± 0.0065` vs PAC `0.7692 ± 0.0019`, Δ = `+0.0074`, 95% CI `[−0.0030, +0.0185]`). Against equally calibrated hard replacement (`0.7792 ± 0.0104`), soft fusion gave ΔMacro-F1 `−0.0026` (`[−0.0091, +0.0037]`) while improving ECE-15, Brier, and NLL. Auxiliary target/span controls showed no consistent advantage over perturbed controls. | [Protocol 20 operating points](paper/review_20261217/supplement/cal_controlled_arms.csv), [paired contrasts](paper/review_20261217/supplement/cal_controlled_contrasts.csv), [mask audit](paper/review_20261217/supplement/mask_overlap_by_seed.csv) |
| What about end-to-end latency? | The earlier Protocol 19 timing study (`22.92 ms` mean / `50.52 ms` p95 at 17.8% realized routing) measured a **partially calibrated** implementation and therefore does **not** supply latency for the fully calibrated Algorithm 3 system. A batch-one timing runner for the fully calibrated 5-seed systems is included in [tools/benchmark_review_latency.py](tools/benchmark_review_latency.py) (with online/offline parity tests) and pending execution. | [Earlier P19 latency profile](paper/supplement/latency_profile.json), [P23 runner](tools/benchmark_review_latency.py) |

## Verify the public release

Run from the repository root. **No downloads, GPU, model weights, datasets, or external Python packages** are needed for this first command (tested with Python 3.11):

```sh
python tests/test_release_evidence.py -v
```

This verifies both the 2026-12-17 five-seed DEV aggregates (including exact confusion counts, Proposition 1 error-count identities, and paired bootstrap contrasts) and the earlier 3-seed release tables. It does **not** retrain a model or independently rescore individual comments.

To regenerate the current manuscript figures (`Fig2.pdf` and `Fig3.pdf`) from aggregate CSVs in a fresh Python 3.11 environment:

```sh
python -m pip install -r requirements-figures.txt
python paper/review_20261217/supplement/plot_results.py
```

Outputs are written to `paper/review_20261217/supplement/figures/Fig2.pdf` and `Fig3.pdf`. Figure 1 is available as an [editable diagrams.net drawing](paper/figures/Fig1.drawio) and vector PDF ([Fig1.pdf](paper/review_20261217/source/figures/Fig1.pdf)). The earlier Dec 8 figure generator remains available via `python paper/make_result_figures.py`.

## Model tests and private-input verification

For the full algorithm, protocol, and unit test suite, install [PyTorch](https://pytorch.org/get-started/locally/) for your platform in a separate Python 3.11 environment (CPU suffices for the public tests), then:

```sh
python -m pip install -r requirements-verification.txt
python -m unittest discover -s tests -q
```

The default suite explicitly skips integration checks requiring the original corpora or a cached tokenizer; it verifies all protocol locks, synthetic algorithm/loss/parity tests, and released aggregates. To **require** those integration checks on a prepared workstation, run in PowerShell:

```powershell
$env:LRE_RESEARCH_ASSETS = "1"
python -m unittest discover -s tests -q
```

With the flag set, missing required inputs fail verification. The research workstation used Python 3.11.9, PyTorch `2.12.0.dev20260408+cu128` and Transformers `5.8.1`. CPU verification is not a reproduction of GPU latency. For model-level replication, obtain the corpora under their access terms, recreate the filtered views, cache the pinned encoders/tokenizers, and train the specified checkpoints using the [protocols](protocols/), [configs](configs/), [model code](src/) and [runners](tools/). The three released reference recipes under `experiments/` are configuration files only. Frozen evaluation scripts guard against overwriting completed audits; use a separate working copy for new runs.

## Data and reuse

No corpus dumps, per-review predictions, or trained checkpoints are distributed. Obtain data from the maintainers: [ViHSD](https://huggingface.co/datasets/uitnlp/vihsd), [ViHOS](https://huggingface.co/datasets/phusroyal/ViHOS), [ViTHSD](https://huggingface.co/datasets/sonlam1102/vithsd), [ViCorpReviews (agreement required)](https://github.com/khanhlonguit/ViCorpReviews), [ViCTSD](https://github.com/tarudesu/ViCTSD), and [SEAHateCheck](https://github.com/Social-AI-Studio/SEAHateCheck).

The authors have not designated a software reuse license for their code in this release. Dataset, pretrained-model and third-party template terms remain separate. Cite [PAC-HateDet](https://doi.org/10.1109/ETECOM71863.2026.11811247) for the conference model; that DOI is not the DOI of this journal manuscript.
