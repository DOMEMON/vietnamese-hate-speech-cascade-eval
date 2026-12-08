# Protocol 20 (V3): Calibration-Controlled Factorial Ablation (`Temperature Scaling` × `Fusion Rule`)

Date: 2026-11-23 (UTC+7). Post-hoc controlled mechanism ablation under
[Protocol 20](../../protocols/20_calibration_controlled_cascade_v3_20261123.md) and
[configs/calibration_controlled_cascade_v3.json](../../configs/calibration_controlled_cascade_v3.json),
leaving Protocols 18 and 19 completely untouched. Zero new training; zero raw-text export;
strict write-once guard in [evaluate_calibration_controlled_cascade_v3_20261123.py](../../tools/evaluate_calibration_controlled_cascade_v3_20261123.py).

> **Scope Disclosure:** `ViCorpReviews TEST` (2,122 rows) was already opened in Protocol 18.
> Protocol 20 is a **post-hoc apples-to-apples ablation** separating DEV temperature scaling $(T_1, T_2)$
> from soft collaborative fusion (`0.5 c1 + 0.5 c2`), NOT a new independent holdout confirmation.

---

## 1. Full 20-Arm Apples-to-Apples Table on `ViCorpReviews TEST` (2,122 rows, 3 paired seeds)

All temperatures ($T_{\text{PhoBERT}} = 1.29/2.43/2.43$, $T_{\text{PAC}} = 1.58/2.38/2.40$,
$T_{\text{KD}} = 1.75/2.57/2.51$, $T_{\text{XLMR}} = 4.29/4.15/2.44$) and routing thresholds
($\tau_{10\%}, \tau_{20\%}, \tau_{30\%}, \gamma_{20\%}$) are fitted strictly on `ViCorpReviews DEV`.

| System | Realized Stage-2 | Macro-F1 (Mean ± SD) | **ECE-15 (Mean ± SD)** | **Brier (Mean ± SD)** | **NLL (Mean ± SD)** |
|---|---:|---:|---:|---:|---:|
| `phobert_linear_uncal` | `0.0%` | `0.761431 ± 0.0036` | `0.0956 ± 0.0428` | `0.2581 ± 0.0243` | `0.5362 ± 0.1203` |
| `phobert_linear_cal` | `0.0%` | `0.761431 ± 0.0036` | `0.0451 ± 0.0149` | `0.2255 ± 0.0043` | `0.3972 ± 0.0105` |
| `phobert_pac_uncal` | `0.0%` | `0.769171 ± 0.0019` | `0.0895 ± 0.0251` | `0.2494 ± 0.0173` | `0.5008 ± 0.0806` |
| **`phobert_pac_cal`** *(Best 0%-cost calibration)* | `0.0%` | `0.769171 ± 0.0019` | **`0.0249 ± 0.0096`** | `0.2232 ± 0.0038` | `0.3880 ± 0.0099` |
| `student_kd_uncal` | `0.0%` | `0.761948 ± 0.0033` | `0.1091 ± 0.0183` | `0.2619 ± 0.0149` | `0.5582 ± 0.0948` |
| `student_kd_cal` | `0.0%` | `0.761948 ± 0.0033` | `0.0437 ± 0.0074` | `0.2243 ± 0.0041` | `0.3962 ± 0.0097` |
| `xlmr_large_uncal` | `100.0%` | `0.777328 ± 0.0074` | `0.1286 ± 0.0205` | `0.2761 ± 0.0223` | `0.9125 ± 0.3107` |
| `xlmr_large_cal` | `100.0%` | `0.777328 ± 0.0074` | `0.0461 ± 0.0123` | `0.2238 ± 0.0068` | `0.4066 ± 0.0205` |
| `online_random20_allcal` | `19.9%` | `0.766352 ± 0.0044` | `0.0417 ± 0.0129` | `0.2224 ± 0.0042` | `0.3930 ± 0.0110` |
| `online_entropy_replace_uncal_tau20` | `19.9%` | `0.779188 ± 0.0104` | `0.1178 ± 0.0194` | `0.2694 ± 0.0192` | `0.7402 ± 0.1337` |
| **`online_entropy_replace_allcal_tau20`** *(Cal Hard)* | `19.9%` | `0.779188 ± 0.0104` | `0.0499 ± 0.0120` | `0.2220 ± 0.0080` | `0.3973 ± 0.0124` |
| `online_maxprob_replace_allcal_tau20` | `19.9%` | `0.778788 ± 0.0102` | `0.0505 ± 0.0108` | `0.2222 ± 0.0080` | `0.3980 ± 0.0118` |
| `online_entropy_soft_uncal_tau20` | `19.9%` | `0.775201 ± 0.0078` | `0.0862 ± 0.0223` | `0.2422 ± 0.0147` | `0.5098 ± 0.0999` |
| `online_entropy_soft_partialcal_tau20` *(P19)* | `19.9%` | `0.776555 ± 0.0065` | `0.0621 ± 0.0198` | `0.2283 ± 0.0087` | `0.4794 ± 0.0835` |
| `online_entropy_soft_allcal_tau10` | `9.7%` | `0.772570 ± 0.0082` | `0.0422 ± 0.0140` | `0.2209 ± 0.0061` | `0.3905 ± 0.0116` |
| **`online_entropy_soft_allcal_tau20`** *(Cal Soft 20%)* | **`19.9%`** | `0.776555 ± 0.0065` | **`0.0394 ± 0.0095`** | **`0.2153 ± 0.0046`** | **`0.3831 ± 0.0092`** |
| `online_maxprob_soft_allcal_tau20` | `19.9%` | `0.776434 ± 0.0074` | `0.0396 ± 0.0091` | `0.2154 ± 0.0046` | `0.3833 ± 0.0090` |
| **`online_entropy_soft_allcal_tau30`** *(Cal Soft 30%)* | **`30.1%`** | **`0.779440 ± 0.0023`** | **`0.0331 ± 0.0110`** | **`0.2111 ± 0.0035`** | **`0.3765 ± 0.0074`** |
| `full_ensemble_uncal` | `100.0%` | `0.776442 ± 0.0042` | `0.0762 ± 0.0122` | `0.2319 ± 0.0090` | `0.4700 ± 0.0493` |
| `full_ensemble_allcal` | `100.0%` | `0.778904 ± 0.0021` | `0.0391 ± 0.0068` | `0.2086 ± 0.0037` | `0.3746 ± 0.0076` |

---

## 2. Isolating Temperature Scaling vs. Soft Fusion (5,000 Paired Cluster Bootstrap 95% CIs on All 4 Metrics)

| Apples-to-Apples Contrast (`Candidate - Control`) | $\Delta$ Macro-F1 (95% CI, wins) | $\Delta$ ECE-15 (95% CI, wins) | **$\Delta$ Brier (95% CI, wins)** | **$\Delta$ NLL (95% CI, wins)** |
|---|---:|---:|---:|---:|
| **Effect of Temp Scaling alone:** `replace_allcal - replace_uncal` | `0.0000` (invariant) | **`-0.0679`** `[-0.0741, -0.0597]` (`3/3`) | **`-0.0474`** `[-0.0542, -0.0410]` (`3/3`) | **`-0.3429`** `[-0.3890, -0.2968]` (`3/3`) |
| **Effect of Calibrating Non-Escalated Stage 1:** `soft_allcal - soft_partialcal` | `0.0000` (invariant) | **`-0.0227`** `[-0.0294, -0.0142]` (`3/3`) | **`-0.0130`** `[-0.0163, -0.0097]` (`3/3`) | **`-0.0964`** `[-0.1198, -0.0740]` (`3/3`) |
| **Pure Effect of Soft Fusion (BOTH calibrated):** `soft_allcal_tau20 - replace_allcal_tau20` | `-0.0026` `[-0.0091, +0.0037]` (`1/3`) | **`-0.0105`** `[-0.0144, -0.0018]` (`3/3`) | **`-0.0066`** `[-0.0104, -0.0028]` (`3/3`) | **`-0.0143`** `[-0.0211, -0.0075]` (`3/3`) |
| `soft_allcal_tau20 - maxprob_replace_allcal_tau20` | `-0.0022` `[-0.0090, +0.0044]` (`1/3`) | **`-0.0111`** `[-0.0150, -0.0023]` (`3/3`) | **`-0.0069`** `[-0.0109, -0.0030]` (`3/3`) | **`-0.0150`** `[-0.0222, -0.0080]` (`3/3`) |
| `soft_allcal_tau20 - phobert_linear_cal` | **`+0.0151`** `[+0.0056, +0.0248]` (`3/3`) | `-0.0056` `[-0.0110, +0.0009]` (`2/3`) | **`-0.0101`** `[-0.0141, -0.0064]` (`3/3`) | **`-0.0142`** `[-0.0194, -0.0092]` (`3/3`) |
| `replace_allcal_tau20 - phobert_linear_cal` | **`+0.0178`** `[+0.0058, +0.0298]` (`3/3`) | `+0.0049` `[-0.0040, +0.0110]` (`1/3`) | `-0.0035` `[-0.0111, +0.0038]` (`2/3`) | `+0.0001` `[-0.0116, +0.0113]` (`1/3`) |
| `soft_allcal_tau20 - student_kd_cal` | **`+0.0146`** `[+0.0040, +0.0253]` (`3/3`) | `-0.0042` `[-0.0099, +0.0046]` (`3/3`) | **`-0.0090`** `[-0.0136, -0.0045]` (`3/3`) | **`-0.0131`** `[-0.0196, -0.0071]` (`3/3`) |
| `soft_allcal_tau20 - online_random20_allcal` | **`+0.0102`** `[+0.0018, +0.0188]` (`3/3`) | `-0.0023` `[-0.0078, +0.0039]` (`2/3`) | **`-0.0071`** `[-0.0106, -0.0036]` (`3/3`) | **`-0.0100`** `[-0.0150, -0.0052]` (`3/3`) |
| `soft_allcal_tau20 - xlmr_large_cal` | `-0.0008` `[-0.0116, +0.0099]` (`1/3`) | `-0.0066` `[-0.0146, +0.0042]` (`2/3`) | **`-0.0085`** `[-0.0168, -0.0001]` (`3/3`) | **`-0.0236`** `[-0.0369, -0.0102]` (`3/3`) |
| `soft_allcal_tau20 - phobert_pac_cal` | `+0.0074` `[-0.0030, +0.0185]` (`2/3`) | `+0.0146` `[+0.0054, +0.0207]` (`0/3`) | **`-0.0079`** `[-0.0138, -0.0022]` (`3/3`) | `-0.0050` `[-0.0140, +0.0042]` (`3/3`) |
| `soft_allcal_tau20 - full_ensemble_allcal` | `-0.0023` `[-0.0059, +0.0012]` (`1/3`) | `+0.0003` `[-0.0066, +0.0069]` (`1/3`) | `+0.0068` `[+0.0032, +0.0105]` (`0/3`) | `+0.0085` `[+0.0025, +0.0147]` (`0/3`) |
| `soft_allcal_tau30 - phobert_linear_cal` | **`+0.0180`** `[+0.0078, +0.0283]` (`3/3`) | **`-0.0120`** `[-0.0176, -0.0038]` (`3/3`) | **`-0.0144`** `[-0.0193, -0.0098]` (`3/3`) | **`-0.0207`** `[-0.0273, -0.0144]` (`3/3`) |

**Four Clean Takeaways & Statistical Scope:**
1. **Temperature scaling alone (`replace_allcal - replace_uncal`)** accounts for the largest raw calibration drop (`-0.0679 ECE`, `-0.0474 Brier`, `-0.3429 NLL`) at zero F1 cost.
2. **Soft collaborative fusion adds a consistent proper-scoring gain over calibrated hard replacement (conditional on the 3 fixed seeds):** Holding full DEV temperature scaling $(T_1, T_2)$ and the exact 19.9% escalated subset strictly constant, `soft_allcal_tau20` improves over `replace_allcal_tau20` on `ECE` (`-0.0105 ± 0.0046`, conditional cluster bootstrap 95% CI `[-0.0144, -0.0018]`), `Brier` (`-0.0066 ± 0.0034`, CI `[-0.0104, -0.0028]`), and `NLL` (`-0.0143 ± 0.0063`, CI `[-0.0211, -0.0075]`), while `replace_allcal_tau20` retains a slightly higher mean Macro-F1 (`0.7792` vs `0.7766`, difference `-0.0026`, CI `[-0.0091, +0.0037]` containing 0).
3. **Calibrating non-escalated Stage-1 predictions (`soft_allcal - soft_partialcal`) is a free upgrade:** Applying $T_1$ to the 80% non-escalated rows requires zero extra GPU compute, changes zero argmax labels, and cuts `ECE` from `0.0621` to `0.0394` and `NLL` by `-0.0964`.
4. **Balanced positioning of `phobert_pac_cal`, `soft_allcal_tau20/30`, and `full_ensemble_allcal`:**
   - **`phobert_pac_cal` (Calibrated Adapted PAC, 0% Stage-2 calls)** is a very strong single-encoder baseline: it achieves the **lowest binned `ECE-15` in the entire table (`0.0249 ± 0.0096`)**, and `soft_allcal_tau20`'s advantages over `phobert_pac_cal` on Macro-F1 (`+0.0074`, CI `[-0.0030, +0.0185]`) and NLL (`-0.0050`, CI `[-0.0140, +0.0042]`) both have 95% CIs containing zero (only `Brier` `-0.0079`, CI `[-0.0138, -0.0022]` excludes zero, while `ECE-15` favors `phobert_pac_cal` by `+0.0146`). Thus, cascade does **not** dominate calibrated `Adapted PAC` on all metrics.
   - `soft_allcal_tau30` (`30.1%` Stage-2) reaches `0.7794 ± 0.0023` Macro-F1, which is virtually tied with `replace_allcal_tau20` (`0.7792 ± 0.0104`, difference `+0.0002`), though with lower seed variance and better proper scores (`Brier = 0.2111`, `NLL = 0.3765`).
   - *Statistical caveat:* The 5,000-replicate cluster bootstrap resamples test-set clusters while holding the 3 training seeds (`42, 2024, 3407`) fixed, and CIs are not adjusted for multiple post-hoc comparisons across Protocols 18–20.

---

## 3. Calibrated Selective Abstention (`AURC@[0,1]`) & Escalation-vs-Abstention Budget Coupling

| System (All Probabilities Calibrated on DEV) | **Standard `AURC@[0,1]`** | `pAURC@[0.5,1]` | Online @10% Abstain (`Cov` / Retained MF1 / Err Cap) | Online @20% Abstain (`Cov` / Retained MF1 / Err Cap) |
|---|---:|---:|---|---|
| `phobert_linear_cal_entropy` | `0.038032 ± 0.0014` | `0.072114` | `90.3%` / `0.8016` / `33.7%` | `80.2%` / `0.8300` / `58.8%` |
| `xlmr_large_cal_entropy` | `0.049271 ± 0.0068` | `0.073314` | `89.7%` / `0.8130` / `33.4%` | `80.1%` / `0.8463` / `59.5%` |
| `online_entropy_replace_allcal_tau20_entropy` | `0.038730 ± 0.0033` | `0.070338` | `89.9%` / `0.8115` / `33.3%` | `79.9%` / `0.8466` / `60.9%` |
| **`online_entropy_soft_allcal_tau20_entropy_only`** | **`0.035966 ± 0.0008`** | **`0.067982`** | **`89.7%` / `0.8171` / `36.0%`** | `80.3%` / `0.8407` / `59.3%` |
| `online_entropy_soft_allcal_tau20_disagreement_entropy` | `0.036715 ± 0.0014` | `0.069482` | `89.5%` / `0.8150` / `35.5%` | `80.2%` / `0.8354` / `57.6%` |
| **`online_entropy_soft_allcal_tau30_disagreement_entropy`** | **`0.035776 ± 0.0012`** | **`0.067603`** | **`89.1%` / `0.8198` / `36.4%`** | **`79.9%` / `0.8493` / `60.9%`** |
| `full_ensemble_allcal_disagreement_entropy` | `0.036662 ± 0.0010` | `0.066709` | `89.0%` / `0.8194` / `36.0%` | `79.6%` / `0.8533` / `61.9%` |

**Three Technical Observations:**
1. **Why calibrated `XLM-R-large` (`AURC = 0.0493`) still has poor `AURC@[0,1]`:** In 3-class classification ($K=3$), scalar temperature scaling preserves per-example `argmax` but *does* alter cross-example entropy and `max_prob` ordering (because $\sum_{j=1}^3 p_j^{1/T}$ depends on how mass is split between the 2nd and 3rd classes, shifting `xlmr_large` AURC from `0.0485` uncalibrated to `0.0493` calibrated). However, a single global temperature $T > 1$ reduces confidence across *both* correct and incorrect examples rather than selectively targeting errors. By contrast, by convexity of the maximum, $p_{\text{mix}} = \frac{1}{2}\tilde{p}_1 + \frac{1}{2}\tilde{p}_2$ always satisfies $\max_j p_{\text{mix},j} \le \frac{1}{2}\max_j \tilde{p}_{1,j} + \frac{1}{2}\max_j \tilde{p}_{2,j}$, with strict inequality whenever the two models have disjoint sets of maximizing classes ($\operatorname{argmax}\tilde{p}_1 \cap \operatorname{argmax}\tilde{p}_2 = \emptyset$, e.g., unique and different top predictions). Under such top-class disagreement, mixture confidence is strictly lower than the average confidence of the two stages (and lower than $\max_j \tilde{p}_{2,j}$ whenever $\max_j \tilde{p}_{2,j} \ge \max_j \tilde{p}_{1,j}$, as is typical on high-entropy escalated items — though $\max_j p_{\text{mix},j}$ can exceed $\max_j \tilde{p}_{2,j}$ if Stage 1 had higher confidence than Stage 2, or exceed $\max_j \tilde{p}_{1,j}$ if Stage 2 had higher confidence than Stage 1).
2. **Mixture entropy alone (`0.0360`) vs. explicit `+ 0.5 * L1` disagreement (`0.0367`) at `tau20`:** Once both stages share a calibrated temperature scale, $H(\frac{1}{2}\tilde{p}_1 + \frac{1}{2}\tilde{p}_2)$ already incorporates inter-model disagreement without adding an extra $0.5\cdot L_1$ offset on escalated items. Reproducible per-seed mask verification ([tools/verify_escalation_abstention_mask_overlap_20261124.py](../../tools/verify_escalation_abstention_mask_overlap_20261124.py), [mask_overlap_analysis.json](../../audits/escalation_abstention_mask_overlap_20261124/mask_overlap_analysis.json)) shows that in Protocol 19 (`soft_partialcal`), leaving non-escalated rows uncalibrated produced strict empirical score separation (`max(non_esc) < thr_dev < min(esc)`) on `ViCorpReviews TEST`, making the @20% abstained mask `100%` identical to the escalated mask on all 3 seeds (`403/403`, `437/437`, `428/428`). In Protocol 20 (`soft_allcal`), calibrating all rows removes that complete empirical separation in this experiment (even though routing, two-model averaging, and adding disagreement can still create score differences around the boundary), so the two masks overlap partially (Jaccard `0.695–0.843` for mixture entropy, retaining `41–71` escalated rows per seed; Jaccard `0.884–0.923` for `disagreement_entropy`, retaining `10–32` escalated rows per seed).
3. **Comparing `tau20` vs. `tau30` under the matched `disagreement_entropy` score:** Holding the `disagreement_entropy` formula fixed (Row 5 vs. Row 6), raising the escalation budget from `20%` (`tau20`) to `30%` (`tau30`) improves @20% online retained Macro-F1 on `ViCorpReviews TEST` from `0.8354` to `0.8493` (`AURC: 0.0367 -> 0.0358`), consistent with avoiding boundary overlap when $k_{\text{esc}} = k_{\text{abs}} = 20\%$. This is a post-hoc empirical observation on `ViCorpReviews` (and at @20% abstention, `replace_allcal_tau20_entropy` `0.8466` and `xlmr_large_cal_entropy` `0.8463` reach similar retained Macro-F1), so $k_{\text{esc}} > k_{\text{abs}}$ should be treated as a practical design consideration rather than a universal law.
