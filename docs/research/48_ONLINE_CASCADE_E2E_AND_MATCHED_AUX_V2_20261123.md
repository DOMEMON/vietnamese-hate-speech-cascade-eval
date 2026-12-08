# Protocol 19 (V2): Online Fixed-Threshold Cascade, True End-to-End Latency, and Matched Auxiliary Functional Controls

Date: 2026-11-23 (UTC+7). Post-hoc technical verification and mechanism control audit under
[Protocol 19](../../protocols/19_cascade_online_e2e_and_aux_functional_v2_20261123.md) and
[configs/cascade_online_e2e_v2.json](../../configs/cascade_online_e2e_v2.json), leaving
Protocol 18 ([audits/calibrated_cascade_analysis_20261123](../../audits/calibrated_cascade_analysis_20261123/))
completely untouched. Zero new model training; zero raw-text export; strict write-once guard in
[evaluate_cascade_online_e2e_v2_20261123.py](../../tools/evaluate_cascade_online_e2e_v2_20261123.py).

> **Explicit Scope Disclosure:** `ViCorpReviews TEST` (2,122 rows) and `ViCTSD TEST` (1,000 rows) were
> already evaluated in Protocol 18. All Protocol 19 metrics on these splits are **post-hoc technical
> verifications and mechanism controls**, NOT a fresh unseen holdout confirmation. No hyperparameters,
> thresholds, or temperatures were tuned on TEST; all thresholds and temperatures are determined
> strictly on `ViCorpReviews DEV`.

---

> **Follow-up Apples-to-Apples Calibration Control (see [Note 49 / Protocol 20 V3](49_CALIBRATION_CONTROLLED_CASCADE_V3_20261123.md)):**
> In Section 1 below, `online_maxprob_replace_tau20` and `online_entropy_replace_tau20` use uncalibrated Stage-1/Stage-2 probabilities (`ECE = 0.1178–0.1183`), whereas `online_entropy_devfitT_tau20` applies DEV-fitted temperature scaling $(T_1, T_2)$ to the escalated 20% (`ECE = 0.0621`). Protocol 20 V3 ([Note 49](49_CALIBRATION_CONTROLLED_CASCADE_V3_20261123.md)) removes this confound by applying the exact same DEV temperatures $(T_1, T_2)$ across all single models, hard replacement (`replace_allcal_tau20`: `ECE = 0.0499`, `Brier = 0.2220`, `NLL = 0.3973`), and 100% of soft-cascade rows (`soft_allcal_tau20`: `ECE = 0.0394`, `Brier = 0.2153`, `NLL = 0.3831`).

## 1. Online Fixed-Threshold Cascade & 3-Way Trade-Off (F1 vs. Calibration vs. Cost)

Unlike Protocol 18's batch top-$k\%$ ranking across a split, Protocol 19 computes fixed scalar
thresholds strictly on `ViCorpReviews DEV` (`entropy_tau10`: `0.8130 / 0.5010 / 0.4954`;
`entropy_tau20`: `0.6884 / 0.1764 / 0.1693`; `maxprob_gamma20`: `0.2767 / 0.0399 / 0.0366`;
`dev_T1`: `1.2915 / 2.4327 / 2.4289`; `dev_T2`: `4.2919 / 4.1495 / 2.4441` for seeds `42 / 2024 / 3407`)
and applies each threshold **independently per example** (verified by unit test `test_online_threshold_per_example_invariance`).

### 1.1 Main Results on `ViCorpReviews TEST` (2,122 rows, 3 paired seeds `42, 2024, 3407`)

| System (True Per-Example Online Routing) | Realized Stage-2 Rate | TEST Macro-F1 (Mean ± SD) | OFF F1 | HATE F1 | CLEAN FPR | **TEST ECE-15 (Mean ± SD)** | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `phobert_linear` *(Stage 1 only)* | `0.0%` | `0.761431 ± 0.003594` | `0.5794` | `0.7846` | `7.00%` | `0.0956 ± 0.0428` | `0.2581` | `0.5362` |
| `phobert_pac` *(Adapted PAC)* | `0.0%` | `0.769171 ± 0.001869` | `0.6025` | `0.7833` | `8.48%` | `0.0895 ± 0.0251` | `0.2494` | `0.5008` |
| `student_kd` *(Protocol 17 KD)* | `0.0%` | `0.761948 ± 0.003281` | `0.5770` | `0.7885` | `7.18%` | `0.1091 ± 0.0183` | `0.2619` | `0.5582` |
| `xlmr_large_linear` *(Stage 2 only)* | `100.0%` | `0.777328 ± 0.007446` | `0.6093` | `0.7963` | `7.20%` | `0.1286 ± 0.0205` | `0.2761` | `0.9125` |
| `online_random_bernoulli20_devfitT` | `20.6% ± 0.6%` | `0.762872 ± 0.005144` | `0.5823` | `0.7860` | `7.12%` | `0.0759 ± 0.0322` | `0.2498` | `0.5048` |
| `online_maxprob_replace_tau10` | `10.0% ± 0.1%` | `0.771636 ± 0.011163` | `0.5956` | `0.7918` | `6.19%` | `0.1158 ± 0.0318` | `0.2717` | `0.6696` |
| `online_maxprob_replace_tau20` | `19.9% ± 0.6%` | `0.778788 ± 0.010154` | `0.6062` | `0.8010` | `6.22%` | `0.1183 ± 0.0182` | `0.2697` | `0.7406` |
| `online_entropy_replace_tau20` | `19.9% ± 0.8%` | **`0.779188 ± 0.010361`** | **`0.6067`** | **`0.8018`** | `6.27%` | `0.1178 ± 0.0194` | `0.2694` | `0.7402` |
| `online_entropy_uncal_tau20` | `19.9% ± 0.8%` | `0.775201 ± 0.007848` | `0.5999` | `0.7984` | `6.37%` | `0.0862 ± 0.0223` | `0.2422` | `0.5098` |
| `online_entropy_softT2_tau10` | `9.7% ± 0.6%` | `0.769439 ± 0.007769` | `0.5896` | `0.7943` | `6.57%` | `0.0860 ± 0.0376` | `0.2489` | `0.5197` |
| `online_entropy_softT2_tau20` | `19.9% ± 0.8%` | `0.770674 ± 0.005362` | `0.5911` | `0.7952` | `6.45%` | `0.0736 ± 0.0275` | `0.2340` | `0.4866` |
| `online_maxprob_devfitT_tau20` | `19.9% ± 0.6%` | `0.776434 ± 0.007417` | `0.6026` | `0.8000` | `6.47%` | `0.0629 ± 0.0189` | `0.2287` | `0.4811` |
| `online_entropy_devfitT_tau10` | `9.7% ± 0.6%` | `0.772570 ± 0.008189` | `0.5957` | `0.7964` | `6.45%` | `0.0817 ± 0.0344` | `0.2466` | `0.5170` |
| **`online_entropy_devfitT_tau20`** | **`19.9% ± 0.8%`** | `0.776555 ± 0.006502` | `0.6025` | `0.8004` | `6.47%` | **`0.0621 ± 0.0198`** | **`0.2283`** | **`0.4794`** |
| `full_ensemble_uncal` *(100%)* | `100.0%` | `0.776442 ± 0.004223` | `0.6030` | `0.7984` | `6.34%` | `0.0762 ± 0.0122` | `0.2319` | `0.4700` |
| `full_ensemble_devfitT` *(100%)* | `100.0%` | `0.778904 ± 0.002127` | `0.6064` | `0.8027` | `6.37%` | **`0.0391 ± 0.0068`** | **`0.2086`** | **`0.3746`** |

### 1.2 Paired Cluster Bootstrap 95% CIs on BOTH Macro-F1 and ECE-15 (5,000 replicates)

| Paired Contrast (`Candidate - Control`) | $\Delta$ Macro-F1 (95% CI, wins) | $\Delta$ ECE-15 (95% CI, improved seeds; negative = better) | Interpretation |
|---|---:|---:|---|
| `online_entropy_devfitT_tau10 - phobert_linear` | **`+0.011138`** `[+0.0039, +0.0186]` (`3/3`) | **`-0.013877`** `[-0.0171, -0.0075]` (`3/3`) | Simultaneous F1 & calibration gain at `9.7%` Stage-2 rate. |
| `online_entropy_devfitT_tau20 - phobert_linear` | **`+0.015124`** `[+0.0054, +0.0248]` (`3/3`) | **`-0.033473`** `[-0.0389, -0.0255]` (`3/3`) | Simultaneous F1 & calibration gain at `19.9%` Stage-2 rate. |
| `online_entropy_devfitT_tau20 - student_kd` | **`+0.014607`** `[+0.0041, +0.0251]` (`3/3`) | **`-0.046956`** `[-0.0524, -0.0374]` (`3/3`) | Decisively outperforms static output-KD on both F1 and ECE. |
| `online_entropy_devfitT_tau20 - online_random_bernoulli20_devfitT` | **`+0.013683`** `[+0.0054, +0.0222]` (`3/3`) | **`-0.013806`** `[-0.0193, -0.0061]` (`2/3`) | Under true online `devfitT`, entropy routing cleanly beats random routing (CI excludes 0). |
| `online_entropy_devfitT_tau20 - phobert_pac` | `+0.007384` `[-0.0035, +0.0180]` (`2/3`) | **`-0.027342`** `[-0.0333, -0.0179]` (`3/3`) | Macro-F1 CI includes 0 (PAC is strong on seed 42); ECE gain is consistent (`3/3`). |
| `online_entropy_devfitT_tau20 - online_maxprob_replace_tau20` | `-0.002233` `[-0.0086, +0.0043]` (`1/3`) | **`-0.056153`** `[-0.0607, -0.0475]` (`3/3`) | **Core trade-off:** Hard replace edges out mean F1 (non-sig, higher SD `0.0102`), while `devfitT` cuts ECE nearly in half (`-5.62pp`, `3/3`). |
| `online_entropy_devfitT_tau20 - online_entropy_replace_tau20` | `-0.002632` `[-0.0091, +0.0037]` (`1/3`) | **`-0.055732`** `[-0.0601, -0.0469]` (`3/3`) | Same calibration effect holding entropy routing strictly constant. |
| `online_entropy_devfitT_tau20 - online_maxprob_devfitT_tau20` | `+0.000122` `[-0.0014, +0.0017]` (`1/3`) | `-0.000814` `[-0.0023, +0.0006]` (`2/3`) | `entropy` and `1 - max_prob` perform nearly identically under identical `devfitT` fusion. |
| `online_maxprob_replace_tau20 - phobert_linear` | **`+0.017357`** `[+0.0051, +0.0294]` (`3/3`) | **`+0.022681`** `[+0.0139, +0.0300]` (`1/3`) | Hard replacement gains Macro-F1 **at the cost of significantly worsening ECE** (`0.0956 -> 0.1183`). |
| `online_entropy_devfitT_tau20 - xlmr_large_linear` | `-0.000773` `[-0.0114, +0.0100]` (`1/3`) | **`-0.066532`** `[-0.0730, -0.0557]` (`3/3`) | Comparable mean F1 at `19.9%` XLM-R calls with `-6.65pp` better ECE (`0.0621` vs `0.1286`). |
| `online_entropy_devfitT_tau20 - full_ensemble_devfitT` | `-0.002348` `[-0.0059, +0.0013]` (`1/3`) | **`+0.023026`** `[+0.0115, +0.0324]` (`1/3`) | Full calibrated ensemble keeps better ECE (`0.0391`) because it also temperature-scales the 80% non-escalated rows. |

**Key Takeaway from the 2×2 Factorial:** Uncertainty routing (`entropy` or `1 - max_prob`) drives the Macro-F1 advantage over random routing (`+0.0137`, 95% CI excluding 0), whereas **DEV-calibrated soft fusion (`devfitT`)** drives the massive calibration advantage (`-0.0562 ECE`, `-0.261 NLL`, `-0.041 Brier`) over hard replacement — because hard replacement injects overconfident `XLM-R-large` probabilities (`ECE = 0.1286`, `NLL = 0.9125`) directly into the borderline region. We explicitly do NOT claim `devfitT` wins Macro-F1 over hard replacement or is statistically equivalent to the 100% calibrated full ensemble.

### 1.3 Online Escalation Rate Drift Under Out-of-Domain Shift

Applying the fixed `ViCorpReviews DEV` threshold $\tau_{20\%}$ per sample without re-tuning:
- In-domain `ViCorpReviews TEST`: **`19.9%`** realized escalation (`9.7%` for $\tau_{10\%}$).
- Out-of-domain `ViCTSD TEST` (VnExpress news): automatically rises to **`35.0%`** (`19.6%` for $\tau_{10\%}$), reflecting Stage-1 uncertainty under domain shift (`AnyHarm MF1 = 0.6211`).
- Diagnostic `SEAHateCheck-vi` (3,165 verified): automatically rises to **`23.5%`** (`15.5%` for $\tau_{10\%}$), where `online_entropy_devfitT_tau20` achieves **`StrictHate MF1 = 0.7266`**, **`AnyHarm MF1 = 0.7271`**, and **`AUROC = 0.7871`** (beating `xlmr_large_linear` `0.7237 / 0.7420` and `full_ensemble_devfitT` `0.7257 / 0.7751`).
- **Deployment implication:** Fixed DEV thresholds track in-domain compute budgets closely, but **budget drift under OOD shift (`19.9% -> 35.0%`)** requires an explicit latency/rate cap or shift monitor in production.

---

## 2. True End-to-End Pipeline Latency on `NVIDIA GeForce RTX 5060 Ti`

Measured directly from raw Vietnamese strings through `PyVi` segmentation, `PhoBERT` tokenization, Stage-1 GPU forward (`bfloat16`), entropy routing, conditional `XLM-R` SentencePiece tokenization, conditional Stage-2 GPU forward, and probability fusion (seed 42 models).

### 2.1 Batched Production Mode (All 2,122 `ViCorpReviews TEST` rows, `max_length=256`, Stage-1 `bs=64`, Stage-2 `bs=32`)

| System | Realized Stage-2 Rows | Stage-1 CPU (`PyVi`+Tok) | Stage-1 GPU | Routing | Stage-2 Tok + GPU | **Total E2E Time** | **E2E ms/row** | GPU-only ms/row |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `phobert_linear` | `0 (0.0%)` | `1.797 s` (`1.031+0.766`) | `6.248 s` | `—` | `—` | **`8.045 s`** | **`3.791`** | `2.944` |
| `xlmr_large_linear` | `2,122 (100%)` | `—` | `—` | `—` | `0.535 + 18.613 s` | **`19.148 s`** | **`9.024`** | `8.771` |
| `online_cascade_tau10` | `191 (9.0%)` | `1.797 s` | `6.248 s` | `0.0002 s` | `0.059 + 1.694 s` | **`9.799 s`** | **`4.618`** | `3.743` |
| `online_cascade_tau20` | `403 (19.0%)` | `1.797 s` | `6.248 s` | `0.0002 s` | `0.113 + 3.593 s` | **`11.750 s`** | **`5.537`** | `4.637` |
| `full_ensemble_100pct` | `2,122 (100%)` | `1.797 s` | `6.248 s` | `—` | `0.535 + 18.613 s` | **`27.193 s`** | **`12.815`** | `11.716` |

- **True Batched E2E Speedup (`tau20`):** **`2.31×`** faster than `full_ensemble_100pct` (`1.63×` faster than `xlmr_large_linear`).
- **GPU-only Batched Speedup (`tau20`):** **`2.53×`** vs. `full_ensemble_100pct` (explaining why Protocol 18's GPU-only linear estimate of `2.50×` overstated true E2E speedup slightly due to fixed Stage-1 `PyVi` + tokenization CPU cost of `1.797 s`).

### 2.2 Streaming Single-Request Mode (`batch_size = 1`, 500 consecutive TEST comments, dynamic length)

| System | Realized Esc. | Mean (ms) | **p50 (ms)** | **p95 (ms)** | **p99 (ms)** | Notes |
|---|---:|---:|---:|---:|---:|---|
| `phobert_linear` | `0.0%` | `17.73` | `16.93` | `23.33` | `31.99` | CPU `PyVi`+Tok `1.02 ms`, GPU `16.71 ms` |
| `phobert_pac` | `0.0%` | `23.38` | `20.78` | `37.31` | `42.15` | CNN+Attention adds `+5.65 ms` mean at `bs=1` |
| `xlmr_large_linear` | `100.0%` | `31.23` | `30.64` | `39.06` | `43.76` | CPU Tok `0.37 ms`, GPU `30.86 ms` |
| `online_cascade_tau10` | `8.0%` | `20.58` | `17.83` | `48.41` | `59.10` | Fast median; sequential tail on escalated rows |
| `online_cascade_tau20` | `17.8%` | **`22.92`** | **`17.50`** | **`50.52`** | **`57.12`** | **`2.14×` mean speedup vs. Full Ensemble**, **`1.36×` vs. XLM-R** |
| `full_ensemble_100pct` | `100.0%` | `49.12` | `47.96` | `61.13` | `74.81` | Always runs both encoders |

- **Critical Systems Finding (Tail Latency):** In single-request streaming (`batch_size = 1`), `online_cascade_tau20` matches fast `PhoBERT-linear` at the median (`p50 = 17.50 ms` vs `16.93 ms`, far faster than `XLM-R` `30.64 ms`), **but has higher p95 tail latency (`50.52 ms`) than standalone `XLM-R-large` (`39.06 ms`)** because escalated items pay Stage 1 and Stage 2 sequentially.

---

## 3. Standard `AURC@[0, 1]` vs. `pAURC@[0.5, 1]` & Online DEV-Threshold Abstention

All retained-subset metrics measure **AI performance on automatically kept comments only**; human moderator accuracy, disagreement, and review cost on abstained items are NOT modeled.

| System | **Standard `AURC@[0,1]`** | `pAURC@[0.5,1]` | Online Target 10% Abstain (Realized Cov / Retained MF1 / Err Captured / CLEAN FPR) | Online Target 20% Abstain (Realized Cov / Retained MF1 / Err Captured / CLEAN FPR) |
|---|---:|---:|---|---|
| `phobert_linear_entropy` | `0.038232 ± 0.001274` | `0.072424 ± 0.002715` | `90.3%` / `0.8019` / `33.7%` / `4.39%` | `80.1%` / `0.8359` / `59.8%` / `2.34%` |
| `xlmr_large_entropy` | `0.048482 ± 0.006811` | `0.072464 ± 0.001610` | `90.1%` / `0.8142` / `32.5%` / `4.90%` | `80.1%` / `0.8441` / `58.8%` / `2.47%` |
| **`online_devfitT_tau20_disagreement_entropy`** | **`0.036856 ± 0.001360`** | **`0.069672 ± 0.003018`** | **`89.5%` / `0.8150` / `35.5%` / `3.76%`** | `80.1%` / `0.8359` / `57.0%` / `2.34%` |
| `full_ensemble_devfitT_disagreement_entropy` | `0.036662 ± 0.001000` | `0.066709 ± 0.001701` | `89.0%` / `0.8194` / `36.0%` / `3.84%` | `79.6%` / `0.8533` / `61.9%` / `2.15%` |

**Two Important Findings:**
1. **`XLM-R-large` fails badly on full-range `AURC@[0,1]` (`0.0485`):** Despite higher full-coverage Macro-F1 than `PhoBERT-linear`, `XLM-R-large`'s severe overconfidence causes high-confidence mistakes that degrade low-coverage risk ranking; the calibrated cascade cuts standard `AURC@[0,1]` by **`24.0%`** relative to `XLM-R-large` (`0.0369` vs `0.0485`) and approaches the calibrated full ensemble (`0.0367`).
2. **Empirical Escalation-vs-Abstention Budget Interaction ($k_{\text{esc}}$ vs. $k_{\text{abs}}$ on `ViCorpReviews`):** At target 10% online abstention (`10.5%` realized, inside the `19.9%` escalated budget), the cascade improves retained Macro-F1 over `PhoBERT-linear` (`0.8150` vs `0.8019`, `3.76%` vs `4.39%` CLEAN FPR, `35.5%` errors captured). At target 20% abstention in Protocol 19 (`online_devfitT_tau20_disagreement_entropy`), only the 20% escalated rows were temperature-softened ($T_1, T_2 > 1$) and given $+0.5\cdot\text{disagreement}$ while the 80% non-escalated rows kept unsoftened $p_1$. Reproducible per-seed boolean mask verification ([tools/verify_escalation_abstention_mask_overlap_20261124.py](../../tools/verify_escalation_abstention_mask_overlap_20261124.py), [mask_overlap_analysis.json](../../audits/escalation_abstention_mask_overlap_20261124/mask_overlap_analysis.json)) confirms that on every seed, the maximum non-escalated deferral score is strictly below the DEV abstention threshold while the minimum escalated deferral score is strictly above it (`seed 42: 0.6879 < 0.7010 < 0.7432`, `403/403` rows identical; `seed 2024: 0.1763 < 0.2644 < 0.5994`, `437/437` rows identical; `seed 3407: 0.1685 < 0.2477 < 0.5443`, `428/428` rows identical — `0` rows symmetric difference across all 3 seeds), which is why the @20% retained metrics in Protocol 19 matched `phobert_linear_entropy` (`0.835878`) identically. When all rows are calibrated on a common scale in Protocol 20 ([Note 49](49_CALIBRATION_CONTROLLED_CASCADE_V3_20261123.md)), that complete empirical separation disappears in this experiment (even though routing, two-model averaging, and adding disagreement can still shift scores around the boundary), so the two sets overlap partially (Jaccard `0.695–0.843` for mixture entropy, retaining `41–71` escalated rows per seed with `@20%` Macro-F1 `0.8407`; Jaccard `0.884–0.923` for `disagreement_entropy`, retaining `10–32` escalated rows per seed with `@20%` Macro-F1 `0.8354` vs `0.8300` for `phobert_linear_cal`), and raising escalation to `30%` (`tau30`) increases @20% retained Macro-F1 to `0.8493`. This budget interaction is an empirical observation on `ViCorpReviews` rather than a universal law.

---

## 4. Matched Factorial Auxiliary Control on `SEAHateCheck-vi` & External TEST (18 Frozen `ViHSD` Checkpoints)

To test whether `ViHSD-MTS`'s high accuracy on non-hate identity/profanity templates (`SEAHateCheck-vi`) was causally driven by auxiliary target/span supervision or by the `ViHSD` training corpus itself, we evaluated all 6 matched `JournalPAC` arms (`M0`, `MT`, `MS`, `MTS`, `TPerm`, `SRand` × seeds `42, 2024, 3407`) sharing the exact same architecture, data pool, and `max_length=128`.

| Matched `ViHSD` Arm (3 seeds) | SHC Strict-Hate MF1 | SHC Any-Harm MF1 | SHC AUROC | `ident_neutral_nh` | `ident_pos_nh` | `profanity_nh` | `counter_quote_nh` | `derog_impl_h` | `ViCTSD` TEST AnyHarm | `ViCorp` TEST 3-Class / Bin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`m0`** *(Main loss only, zero aux)* | **`0.6675 ± 0.0069`** | `0.6752 ± 0.0060` | **`0.7802`** | **`97.1%`** | **`95.0%`** | **`83.3%`** | `24.5%` | `44.2%` | `0.5923` | `0.5234 / 0.7050` |
| `mt` *(+ Target aux)* | `0.6554 ± 0.0153` | `0.6697 ± 0.0178` | `0.7735` | `94.0%` | `92.4%` | `83.3%` | `25.0%` | `46.7%` | `0.5944` | `0.5414 / 0.7096` |
| `ms` *(+ Span aux)* | `0.6562 ± 0.0142` | `0.6780 ± 0.0074` | `0.7761` | `93.6%` | `92.6%` | `83.3%` | `19.7%` | `48.1%` | `0.6019` | `0.5377 / 0.7103` |
| `mts` *(+ Target + Span)* | `0.6610 ± 0.0137` | `0.6731 ± 0.0145` | `0.7786` | `95.8%` | `93.7%` | `83.3%` | `27.5%` | `44.0%` | `0.5928` | `0.5284 / 0.7031` |
| `tperm` *(Permuted target ctrl)* | `0.6558 ± 0.0255` | `0.6774 ± 0.0099` | `0.7781` | `94.0%` | `93.7%` | `83.3%` | `24.7%` | `46.1%` | `0.5969` | `0.5291 / 0.7145` |
| `srand` *(Random span ctrl)* | `0.6571 ± 0.0170` | `0.6729 ± 0.0108` | `0.7676` | `93.3%` | `91.3%` | `83.3%` | `20.1%` | `47.9%` | `0.6027` | `0.5469 / 0.7238` |

**Controlled Auxiliary Supervision Finding:**
- **`M0` (zero target/span loss) equals or beats `MT`, `MS`, and `MTS`** on `ident_neutral_nh` (`97.1%` vs `94.0%–95.8%`), `ident_pos_nh` (`95.0%` vs `92.4%–93.7%`), `profanity_nh` (`83.3%` identical across all 6 arms), overall `Strict-Hate MF1` (`0.6675` vs `0.6554–0.6610`), and `AUROC` (`0.7802` vs `0.7735–0.7786`).
- Paired contrasts show near-zero differences and provide no empirical evidence of a positive benefit from real auxiliary labels over permuted/random controls in this setup (`mt - tperm = -0.0004` Strict MF1, `0.0000` `ident_neutral_nh`; `ms - srand = -0.0009` Strict MF1).
- **Correct Scientific Conclusion:** The matched 18-checkpoint control provides **no evidence that auxiliary target/span supervision causes** the high non-hate identity accuracy observed for `ViHSD` models on `SEAHateCheck-vi`. The remaining behavioral divergence between `ViHSD`-trained models (`93%–97%` non-hate identity accuracy, `44%–48%` implicit derogation) and `ViCorpReviews`-trained models (`70.5%–80.5%` non-hate identity, `81.8%` implicit derogation, `100%` subordinate-clause hate) cannot be attributed solely to domain or ontology either, because the two model families still jointly differ in training corpus/domain/ontology, maximum sequence length (`128` vs `256`), architecture (`JournalPAC` vs `PhoBERT-linear / Cascade`), and training recipe.

---

## 5. Reproducible Artifacts

- Protocol: [protocols/19_cascade_online_e2e_and_aux_functional_v2_20261123.md](../../protocols/19_cascade_online_e2e_and_aux_functional_v2_20261123.md)
- Config: [configs/cascade_online_e2e_v2.json](../../configs/cascade_online_e2e_v2.json)
- Evaluator: [tools/evaluate_cascade_online_e2e_v2_20261123.py](../../tools/evaluate_cascade_online_e2e_v2_20261123.py)
- Unit tests: [tests/test_cascade_online_e2e_v2_20261123.py](../../tests/test_cascade_online_e2e_v2_20261123.py)
- Audit JSON & 6-sheet Workbook: [analysis.json](../../audits/cascade_online_e2e_v2_20261123/analysis.json), [Cascade_Online_E2E_V2_20261123.xlsx](../../audits/cascade_online_e2e_v2_20261123/Cascade_Online_E2E_V2_20261123.xlsx)
