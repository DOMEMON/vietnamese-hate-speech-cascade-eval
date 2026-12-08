# Protocol 20: Calibration-Controlled Factorial Ablation (`Temperature Scaling` × `Fusion Rule`) and Proper Scoring Evaluation (V3)

- **Protocol ID:** `calibration_controlled_cascade_v3_20261123`
- **Date:** 2026-11-23 (UTC+7)
- **Config:** `configs/calibration_controlled_cascade_v3.json`
- **Evaluator:** `tools/evaluate_calibration_controlled_cascade_v3_20261123.py`
- **Audit Output:** `audits/calibration_controlled_cascade_v3_20261123`

## 1. Motivation and Controlled Question

Protocol 19 (V2) showed that online `devfitT` soft cascade (`ECE = 0.0621`, `NLL = 0.4794`) strongly outperformed uncalibrated hard replacement (`ECE = 0.1178`, `NLL = 0.7402`) on probability calibration while achieving comparable Macro-F1 (`0.7766` vs `0.7792`). However, comparing **temperature-scaled soft fusion** against **uncalibrated hard replacement** and **uncalibrated single encoders** leaves an important methodological confound: how much of the calibration and proper-scoring improvement comes from **DEV temperature scaling $(T_1, T_2)$ alone**, and how much comes from **calibrated soft fusion (50/50 averaging on escalated items)**?

Protocol 20 isolates both factors cleanly with zero new model training, zero edits to Protocol 18/19 artifacts, and strict write-once immutability:

1. **Apples-to-Apples Temperature-Scaled Single-Model Baselines:** Fits scalar NLL temperature on `ViCorpReviews DEV` independently for each frozen model (`phobert_linear`, `phobert_pac`, `student_kd`, `xlmr_large_linear`) and evaluates on `ViCorpReviews TEST` (note: scalar temperature scaling preserves `argmax` / Macro-F1 exactly while testing pure post-hoc calibration cost-free).
2. **Full 2×2 Calibration × Fusion Factorial Under Identical Online Routing (`H(p1) >= tau_k`):**
   - `online_entropy_replace_uncal_tau20` (uncalibrated $p_1$, uncalibrated $p_2$ on escalated)
   - `online_entropy_replace_allcal_tau20` (DEV-calibrated $\tilde{p}_1$ on non-escalated, DEV-calibrated $\tilde{p}_2$ on escalated — **calibrated hard replacement**)
   - `online_entropy_soft_partialcal_tau20` (Protocol 19 baseline: uncalibrated $p_1$ on non-escalated, $0.5\tilde{p}_1 + 0.5\tilde{p}_2$ on escalated)
   - `online_entropy_soft_allcal_tau20` (DEV-calibrated $\tilde{p}_1$ on non-escalated, $0.5\tilde{p}_1 + 0.5\tilde{p}_2$ on escalated — **fully calibrated soft cascade**)
   - Plus `1 - max_prob` routing (`online_maxprob_replace_allcal_tau20`, `online_maxprob_soft_allcal_tau20`), `tau10`, `tau30`, `online_random_bernoulli20_allcal`, and `full_ensemble_allcal`.
3. **5,000-Replicate Paired Cluster Bootstrap 95% CIs on ALL FOUR Metrics:** `Macro-F1`, `ECE-15`, **`Brier Score`**, and **`NLL`** (the latter two being strictly proper scoring rules independent of histogram binning).
4. **Calibrated Selective Abstention (`AURC@[0,1]` & `pAURC@[0.5,1]`) and $k_{\text{esc}} > k_{\text{abs}}$ Verification:** Tests whether calibrating non-escalated Stage-1 probabilities ($\tilde{p}_1$) and setting $k_{\text{esc}} = 30\% > k_{\text{abs}} = 20\%$ improves online selective abstention over `phobert_linear_cal`, `xlmr_large_cal`, and `online_entropy_replace_allcal_tau20`.

## 2. Explicit Scope Disclosure

`ViCorpReviews TEST` (2,122 rows) was previously opened in Protocol 18. Protocol 20 is strictly a **post-hoc controlled mechanism ablation** on frozen checkpoints, NOT a new independent holdout confirmation. All temperatures and thresholds are computed mechanically on `ViCorpReviews DEV` only.
