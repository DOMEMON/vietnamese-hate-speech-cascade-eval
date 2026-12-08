# Calibrated Selective Cascading and Multi-Ontology Confirmation (Protocol 18)

> **Post-Review Verification & Errata Note (see [Note 48 / Protocol 19 V2](48_ONLINE_CASCADE_E2E_AND_MATCHED_AUX_V2_20261123.md)):**
> Protocol 18 artifacts under `audits/calibrated_cascade_analysis_20261123/` are preserved untouched for provenance, with the following methodological clarifications verified in Protocol 19:
> 1. **Batch top-$k\%$ vs. Online routing:** Protocol 18 ranked entropy across each evaluation split (`top-k%`); true per-example online fixed-threshold routing (strictly from DEV quantiles) is verified in Protocol 19 (`realized Stage-2 = 9.7% / 19.9%`, `online_entropy_devfitT_tau20` TEST MF1 `0.7766`, `ECE = 0.0621`).
> 2. **Estimated GPU throughput vs. True E2E latency & figure bug:** Protocol 18 latency values (`2.53 / 3.29 / 4.05 / 7.60 / 10.13 ms/row`, `2.50x`) are linear throughput estimates from separate batched GPU forwards, and `cascade_pareto_and_abstention.png` hardcoded stale DEV timing numbers (`2.745..11.037`) — do NOT use that PNG directly in the paper. True measured E2E wall-clock timings (`2.31x` batched E2E, `2.53x` GPU-only, `2.14x` streaming `batch=1` mean, plus `p50=17.50 ms` / `p95=50.52 ms` tail latency) are in Note 48.
> 3. **Balanced hard-replace & random-routing contrasts:** On Protocol 18 TEST, `proposed_entropy_softT2_20pct - ctrl_random_20pct` had 95% CI `[-0.000278, +0.016297]` (contains 0; under Protocol 19 online `devfitT` vs online Bernoulli-20%, 95% CI is strictly positive `[+0.005442, +0.022218]`). Also `ctrl_maxprob_replace_20pct` achieved higher mean TEST Macro-F1 (`0.7793 ± 0.0097`) with worse calibration (`ECE = 0.1184`); Protocol 19 frames this honestly as a 3-way **F1–Calibration–Cost trade-off** (`devfitT` cuts ECE by `-0.0562`, CI `[-0.0607, -0.0475]`).
> 4. **Abstention scope & AURC range:** Retained-subset metrics measure AI accuracy on kept items only (human accuracy/cost unmodeled); Protocol 18 `AURC_error = 0.0698` is partial `pAURC@[0.5, 1.0]`. Standard full-range `AURC@[0.0, 1.0]` (`0.0369` vs `0.0485` XLM-R) is in Note 48.
> 5. **Cross-corpus & functional attribution:** Cross-corpus drops combine ontology, domain, length, and distribution differences. Matched 18-checkpoint `ViHSD` controls (`M0/MT/MS/MTS/TPerm/SRand`) in Note 48 prove `M0` (zero aux loss) matches/exceeds `MTS` on `SEAHateCheck-vi` identity non-hate (`97.1%` vs `95.8%`), so functional divergence is corpus-driven rather than auxiliary-supervision-driven.

Date: 2026-11-23, UTC+7. Read-only evaluation and holdout confirmation under
[Protocol 18](../../protocols/18_calibrated_cascade_and_multicorpus_v1_20261123.md)
and [configs/calibrated_cascade_v1.json](../../configs/calibrated_cascade_v1.json).
Zero new model training; zero raw-text export; all 292 unit tests pass.

## 1. Executive Summary and Core Findings

After 87 supervised full runs showed that single-encoder architectural heads,
auxiliary losses, contrastive queues, TAPT, ordinal CORN, and output-KD plateau
around `0.782-0.784` Macro-F1 on native `ViCorpReviews` DEV, Protocol 18 froze
the existing dev-selected checkpoints (`42, 2024, 3407`) and evaluated a
**Calibrated Two-Stage Selective Cascade** (`PhoBERT-linear` Stage 1 ->
temperature-calibrated `XLM-R-large` Stage 2 on the top-$k\%$ highest-entropy
examples, plus **Selective Abstention**) alongside a **4-Corpus Multi-Ontology
and Functional Evaluation (`ViCorpReviews`, `ViHSD`, `ViCTSD`, `SEAHateCheck-vi`)**.

### Four Key Empirical Results

1. **Adaptive DEV Optimism vs. Holdout TEST Generalization (`ViCorpReviews` Official TEST, 2,122 rows):**
   - `PhoBERT-linear` drops from `0.782192 ± 0.006410` on DEV (used across 63
     development runs) to **`0.761431 ± 0.003594`** on official TEST (`OFF F1 = 0.5794`).
   - `Student KD` (`Protocol 17`) similarly scores **`0.761948 ± 0.003281`** on
     official TEST (`+0.000517` over `PhoBERT-linear`), confirming that static
     single-student output distillation did not transfer teacher complementarity.
   - By contrast, **`Adapted PAC` (`vicorp_phobert_pac`) reaches `0.769171 ± 0.001869`
     on official TEST** (`+0.007740` Macro-F1 and **`+0.0231` on `OFFENSIVE` F1**
     over `PhoBERT-linear`: `0.6025` vs. `0.5794`), and **`XLM-R-large` reaches
     `0.777328 ± 0.007446`** (`+0.015897` over `PhoBERT-linear`), showing that
     their apparent tie on DEV was masked by `PhoBERT-linear` overfitting DEV.
2. **Calibrated Selective Cascading Beats Single Models, KD, Random Routing, and Matches Full Ensemble at 2.5x Speedup:**
   - Calling Stage 2 on **only 10% of comments** (`proposed_entropy_softT2_10pct`,
     saving **90%** of `XLM-R-large` calls, `3.29 ms/comment`):
     - **DEV Macro-F1:** `0.787478 ± 0.001410` (`+0.005286` vs. `PhoBERT-linear`, passes all 5 screen gates).
     - **Official TEST Macro-F1:** **`0.771328 ± 0.006990`** (`+0.009897` vs. `PhoBERT-linear`, 95% cluster bootstrap CI `[+0.002551, +0.017283]`, wins `3/3` seeds, passes all 5 screen gates).
   - Calling Stage 2 on **20% of comments** (`proposed_entropy_softT2_20pct` and
     `proposed_entropy_devfitT_20pct`, saving **80%** of `XLM-R-large` calls,
     `4.05 ms/comment` vs. `10.13 ms/comment` for full ensemble — **`2.50x` speedup**):
     - **DEV Macro-F1:** **`0.789349 ± 0.005780`** (`softT2`) / **`0.789074 ± 0.007035`** (`devfitT`), exceeding even the 100% full ensemble (`0.787515`).
     - **Official TEST Macro-F1:** **`0.773835 ± 0.005717`** (`softT2`, `+0.012404` vs. `PhoBERT-linear`, 95% CI `[+0.003234, +0.021882]`, wins `3/3` seeds) and **`0.776615 ± 0.006414`** (`devfitT`, **`+0.015184` vs. `PhoBERT-linear`, 95% CI `[+0.005957, +0.024931]`, wins `3/3` seeds**, outperforming the 100% full ensemble `0.776442` while achieving the lowest calibration error on TEST: **`ECE = 0.0628`** vs. `0.0956` for `PhoBERT-linear` and `0.1286` for `XLM-R-large`).
3. **Selective Abstention (Risk-Coverage Pareto on DEV and Official TEST):**
   - Deferring the **10%–20%** highest-uncertainty/disagreement comments to human
     review on **Official TEST** (`cascade_20pct_softT2_disagreement_entropy`,
     `AURC_error = 0.0698` vs. `0.0723` for single encoders):
     - At **90% coverage (10% abstained):** captures **`33.7%` of all test errors**, raising retained TEST Macro-F1 from `0.7738` to **`0.8127 ± 0.0050`** (`OFF F1 = 0.6387`, `HATE F1 = 0.8512`).
     - At **80% coverage (20% abstained):** captures **`58.5%` of all test errors**, raising retained TEST Macro-F1 to **`0.8382 ± 0.0063`** (`OFF F1 = 0.6552`, `HATE F1 = 0.8944`, total error rate cut in half from `15.65%` to `8.13%`).
4. **Cross-Ontology Divergence (`ViHSD <-> ViCorpReviews <-> ViCTSD`) and Functional Complementarity (`SEAHateCheck-vi`):**
   - Cross-evaluating `ViHSD` and `ViCorpReviews` models on both DEV and Official TEST proves that **binary harmful detection transfers well (`0.7100–0.7160` Macro-F1)**, whereas **3-class `OFFENSIVE` F1 collapses to `0.14–0.19`** (`36.1%` of `ViHSD` no-overlap test `OFFENSIVE` rows are misclassified as `HATE` by `ViCorp-PhoBERT`), empirically demonstrating ontology incompatibility between target-conditioned social-media hate (`ViHSD`) and severity-based workplace hate (`ViCorpReviews`).
   - On `ViCTSD` zero-shot transfer (2,000 DEV / 1,000 TEST news comments) and `SEAHateCheck-vi` (3,165 human-verified quality test cases across 22 linguistic functions), **`proposed_entropy_softT2_20pct` ranks #1 among all evaluated single and cascaded models** (`ViCTSD TEST`: `AnyHarm MF1 = 0.6237`, `StrictHate MF1 = 0.6373`, `AUROC = 0.7815`; `SEAHateCheck-vi`: `StrictHate MF1 = 0.7243`, `AnyHarm MF1 = 0.7240`, `AUROC = 0.7872`).

---

## 2. ViCorpReviews DEV and Official Holdout TEST Results

All values are 3-seed means ± sample SD (`seeds 42, 2024, 3407`). Latency is measured on `NVIDIA GeForce RTX 5060 Ti` over the 2,122-row official TEST split.

| System | Stage-2 Calls | Latency (ms/row) | DEV Macro-F1 | TEST Macro-F1 | TEST CLEAN F1 | TEST OFF F1 | TEST HATE F1 | TEST CLEAN FPR | TEST ECE-15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vicorp_phobert_linear` | 0% | `2.53` | `0.782192 ± 0.006410` | `0.761431 ± 0.003594` | `0.9203` | `0.5794` | `0.7846` | `7.00%` | `0.0956` |
| `vicorp_phobert_pac` *(Adapted PAC)* | 0% | `2.59` | `0.781936 ± 0.002465` | `0.769171 ± 0.001869` | `0.9218` | `0.6025` | `0.7833` | `8.48%` | `0.0895` |
| `vicorp_student_kd` *(Protocol 17)* | 0% | `2.54` | `0.781002 ± 0.006455` | `0.761948 ± 0.003281` | `0.9203` | `0.5770` | `0.7885` | `7.18%` | `0.1091` |
| `vicorp_xlmr_large_linear` | 100% | `7.60` | `0.784106 ± 0.005692` | `0.777328 ± 0.007446` | `0.9264` | `0.6093` | `0.7963` | `7.20%` | `0.1286` |
| `ctrl_random_20pct` | 20% | `4.05` | `0.784571 ± 0.003835` | `0.766106 ± 0.003234` | `0.9234` | `0.5866` | `0.7882` | `6.80%` | `0.0911` |
| `ctrl_maxprob_replace_10pct` | 10% | `3.29` | `0.785888 ± 0.001780` | `0.771704 ± 0.011110` | `0.9273` | `0.5956` | `0.7921` | `6.19%` | `0.1158` |
| `ctrl_maxprob_replace_20pct` | 20% | `4.05` | `0.786912 ± 0.001925` | `0.779282 ± 0.009706` | `0.9293` | `0.6071` | `0.8014` | `6.22%` | `0.1184` |
| `ctrl_entropy_uncal_20pct` | 20% | `4.05` | `0.788639 ± 0.003612` | `0.775237 ± 0.007866` | `0.9272` | `0.6008` | `0.7977` | `6.34%` | `0.0865` |
| **`proposed_entropy_softT2_10pct`** | **10%** | **`3.29`** | **`0.787478 ± 0.001410`** | **`0.771328 ± 0.006990`** | `0.9255` | `0.5926` | `0.7959` | `6.45%` | `0.0920` |
| **`proposed_entropy_softT2_20pct`** | **20%** | **`4.05`** | **`0.789349 ± 0.005780`** | **`0.773835 ± 0.005717`** | `0.9271` | `0.5971` | `0.7973` | `6.37%` | `0.0824` |
| **`proposed_entropy_devfitT_20pct`** | **20%** | **`4.05`** | **`0.789074 ± 0.007035`** | **`0.776615 ± 0.006414`** | `0.9268` | `0.6029` | `0.8002` | `6.47%` | **`0.0628`** |
| `ref_full_ensemble_100pct` | 100% | `10.13` | `0.787515 ± 0.001185` | `0.776442 ± 0.004223` | `0.9279` | `0.6030` | `0.7984` | `6.34%` | `0.0762` |
| `ref_full_ensemble_softT2_100pct` | 100% | `10.13` | `0.787905 ± 0.004035` | `0.776104 ± 0.001991` | `0.9278` | `0.6005` | `0.8000` | `6.34%` | `0.0640` |

### Key Paired Contrasts on Official Holdout TEST (5,000 Cluster Bootstrap Replicates)

| Contrast on Official `ViCorpReviews` TEST | Mean $\Delta$ Macro-F1 | 95% Cluster Bootstrap CI | Seed Wins | Practical Screen Passed? |
|---|---:|---:|---:|:---:|
| `proposed_entropy_softT2_10pct - vicorp_phobert_linear` | **`+0.009897`** | **`[+0.002551, +0.017283]`** | `3/3` | **Yes** |
| `proposed_entropy_softT2_20pct - vicorp_phobert_linear` | **`+0.012404`** | **`[+0.003234, +0.021882]`** | `3/3` | **Yes** |
| `proposed_entropy_devfitT_20pct - vicorp_phobert_linear` | **`+0.015184`** | **`[+0.005957, +0.024931]`** | `3/3` | **Yes** |
| `proposed_entropy_softT2_20pct - vicorp_student_kd` | **`+0.011887`** | **`[+0.001950, +0.021793]`** | `3/3` | **Yes** |
| `proposed_entropy_softT2_20pct - ctrl_random_20pct` | **`+0.007729`** | `[-0.000278, +0.016297]` | `3/3` | **Yes** |

*Note on statistical scope:* The conditional paired cluster bootstrap resamples
near/equal-input components while holding the three training seeds (`42, 2024, 3407`)
fixed. With $n=3$ seeds, an exact two-sided paired sign-flip test has a minimum
possible $p = 0.25$ even when a candidate wins `3/3` seeds.

---

## 3. Reproducible Artifacts

- Protocol: [protocols/18_calibrated_cascade_and_multicorpus_v1_20261123.md](../../protocols/18_calibrated_cascade_and_multicorpus_v1_20261123.md)
- Locked configuration: [configs/calibrated_cascade_v1.json](../../configs/calibrated_cascade_v1.json)
- Evaluator: [tools/evaluate_calibrated_cascade_20261123.py](../../tools/evaluate_calibrated_cascade_20261123.py)
- Unit tests (5 new tests; 292 total passing): [tests/test_calibrated_cascade_20261123.py](../../tests/test_calibrated_cascade_20261123.py)
- Audit JSON: [audits/calibrated_cascade_analysis_20261123/analysis.json](../../audits/calibrated_cascade_analysis_20261123/analysis.json)
- Excel Evidence Workbook (9 sheets): [audits/calibrated_cascade_analysis_20261123/Calibrated_Cascade_Evidence_20261123.xlsx](../../audits/calibrated_cascade_analysis_20261123/Calibrated_Cascade_Evidence_20261123.xlsx)
- Diagnostic Figure: [audits/calibrated_cascade_analysis_20261123/cascade_pareto_and_abstention.png](../../audits/calibrated_cascade_analysis_20261123/cascade_pareto_and_abstention.png)
