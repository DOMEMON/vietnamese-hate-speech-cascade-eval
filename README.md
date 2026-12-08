# Evaluating Vietnamese Hate and Offensive Speech Detection
**Cross-Corpus Overlap, Label Transfer, and Two-Stage Inference**

Hoan Bui ([ORCID](https://orcid.org/0009-0006-4501-6470)) and Nhat-Tung Le ([ORCID](https://orcid.org/0000-0002-7210-3426)), FPT University, Ho Chi Minh City, Vietnam.

Research code and aggregate evidence accompanying the journal manuscript. Start with the [manuscript PDF](paper/journal.pdf), [architecture diagram](paper/figures/Fig1.pdf), or [supplementary tables](paper/supplement). The preceding [PAC-HateDet conference paper](https://doi.org/10.1109/ETECOM71863.2026.11811247) describes a single-encoder classifier; the journal study evaluates dataset overlap, label transfer, and conditional two-encoder inference.

## What the results establish

| Question | Finding and scope | Evidence |
| --- | --- | --- |
| Are the corpus splits independent? | ViHOS and ViTHSD already document reusing ViHSD comments. We quantify directional overlap, not a newly discovered origin: 1,546 of 1,800 ViTHSD test rows match ViHSD train (85.9%); 970 ViTHSD train rows match ViHSD test. These are query-row counts, not unique comments or measured F1 inflation. | [Overlap audit](audits/vithsd_integrity_report.md), [directional counts](paper/supplement/exact_overlap.csv) |
| Do labels transfer? | For ViHSD-trained PAC on the workplace test set, binary harmfulness Macro-F1 is 0.7100, but OFFENSIVE class F1 is 0.1849. The reverse direction is reported separately. Target/span controls do not establish a benefit on neutral identity mentions. | [Transfer](paper/supplement/cross_corpus_ontology.csv), [matched functional controls](paper/supplement/matched_aux_shc_22_funcs.csv) |
| When is a second encoder useful? | On 2,122 workplace test reviews, the fully calibrated soft cascade routes 19.9% to XLM-R-large. Three-seed Macro-F1 is 0.7766 ± 0.0065 (sample SD). Against hard replacement at the same budget, ΔMacro-F1 is −0.0026 (paired 95% interval −0.0091 to +0.0037); ECE-15, Brier and NLL improve. Neither a Macro-F1 win over hard replacement nor superiority over adapted PAC is established. | [Protocol 20 operating points](paper/supplement/cal_controlled_arms.csv), [paired contrasts](paper/supplement/cal_controlled_contrasts.csv) |
| What does routing cost? | **Separate measurement:** Protocol 19 timed the **partially calibrated** implementation on an RTX 5060 Ti. At a nominal 20% budget, 17.8% of 500 single requests were escalated. Mean latency was 22.92 ms (49.12 ms for the full ensemble); p95 was 50.52 ms (39.06 ms for XLM-R alone). These are **not** timings for Protocol 20's fully calibrated system or its 30% budget. | [Latency measurements](paper/supplement/latency_profile.json), [Figure 3](paper/figures/Fig3.pdf) |

Protocols [19](protocols/19_cascade_online_e2e_and_aux_functional_v2_20261123.md) and [20](protocols/20_calibration_controlled_cascade_v3_20261123.md) reused splits already scored in [Protocol 18](protocols/18_calibrated_cascade_and_multicorpus_v1_20261123.md). These are post-hoc comparisons, not prospective holdout tests. Escalation runs a second model; abstention withholds a prediction. The [per-seed mask audit](paper/supplement/mask_overlap_by_seed.csv) distinguishes the two.

## Verify the public release

Run from the repository root. **No downloads, GPU, model weights, datasets, or Python packages** are needed for this first command (tested with Python 3.11):

```sh
python tests/test_release_evidence.py -v
```

This checks that shared audit and supplement tables agree, verifies the query-side overlap counts and calibrated operating point, and traces the latency figures to Protocol 19. It does **not** retrain a model or independently rescore individual comments.

To regenerate Figures 2 and 3, activate a fresh Python 3.11 environment, then run:

```sh
python -m pip install -r requirements-figures.txt
python paper/make_result_figures.py
```

Outputs: [Fig2.pdf](paper/figures/Fig2.pdf) and [Fig3.pdf](paper/figures/Fig3.pdf). Figure 1 is an [editable diagrams.net drawing](paper/figures/Fig1.drawio).

## Model tests and private-input verification

For the wider algorithm/test suite, install [PyTorch](https://pytorch.org/get-started/locally/) for your platform in a separate Python 3.11 environment (CPU suffices for the public tests), then:

```sh
python -m pip install -r requirements-verification.txt
python -m unittest discover -s tests -q
```

The default suite explicitly skips integration checks requiring the original corpora or a cached tokenizer; it still verifies the protocol metadata, synthetic algorithm tests and released aggregates. To **require** those integration checks on a prepared workstation, run in PowerShell:

```powershell
$env:LRE_RESEARCH_ASSETS = "1"
python -m unittest discover -s tests -q
```

With the flag set, missing required inputs fail verification. The research workstation used Python 3.11.9, PyTorch `2.12.0.dev20260408+cu128` and Transformers `5.8.1`. CPU verification is not a reproduction of GPU latency. For model-level replication, obtain the corpora under their access terms, recreate the guarded views, cache the pinned encoders/tokenizers, and train the specified checkpoints using the [protocols](protocols/), [configs](configs/), [model code](src/) and [runners](tools/). The three released reference recipes under `experiments/` are configuration files only. The original private directory tree is not a downloadable dependency. Frozen evaluation scripts guard against overwriting completed audits; use a separate working copy for new runs.

## Data and reuse

No corpus dumps, per-review predictions, or trained checkpoints are distributed. Obtain data from the maintainers: [ViHSD](https://huggingface.co/datasets/uitnlp/vihsd), [ViHOS](https://huggingface.co/datasets/phusroyal/ViHOS), [ViTHSD](https://huggingface.co/datasets/sonlam1102/vithsd), [ViCorpReviews (agreement required)](https://github.com/khanhlonguit/ViCorpReviews), [ViCTSD](https://github.com/tarudesu/ViCTSD), and [SEAHateCheck](https://github.com/Social-AI-Studio/SEAHateCheck).

The authors have not designated a software reuse license for their code in this release. Dataset, pretrained-model and third-party template terms remain separate. Cite [PAC-HateDet](https://doi.org/10.1109/ETECOM71863.2026.11811247) for the conference model; that DOI is not the DOI of this journal manuscript.
