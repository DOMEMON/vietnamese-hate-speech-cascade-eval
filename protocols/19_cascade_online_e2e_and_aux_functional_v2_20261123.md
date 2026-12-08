# Protocol 19: Online Fixed-Threshold Cascade, True End-to-End Latency, and Matched Auxiliary Functional Controls (V2)

- **Protocol ID:** `cascade_online_e2e_and_aux_functional_v2_20261123`
- **Date:** 2026-11-23 (UTC+7)
- **Config:** `configs/cascade_online_e2e_v2.json`
- **Evaluator:** `tools/evaluate_cascade_online_e2e_v2_20261123.py`
- **Audit Output:** `audits/cascade_online_e2e_v2_20261123`

## 1. Purpose and Explicit Scope Disclosure

This protocol addresses the technical and methodological gaps identified in the post-Protocol-18 review without modifying any Protocol 18 artifacts (`audits/calibrated_cascade_analysis_20261123/` remains intact) and without any new model training:

1. **Online Fixed-Threshold Routing (replacing batch top-k% quantile selection):** Scalar routing thresholds ($\tau_{10\%}, \tau_{20\%}$ for Stage-1 Shannon entropy; $\gamma_{10\%}, \gamma_{20\%}$ for Stage-1 `1 - max_prob`) and temperature parameters $(T_1, T_2)$ are computed strictly on `ViCorpReviews DEV` (2,120 rows) and applied independently per example on `ViCorpReviews TEST` (2,122 rows), `ViCTSD TEST` (1,000 rows), and `SEAHateCheck-vi` (3,165 human-verified rows). Both the target DEV budget and the actual realized escalation rate on each target split are reported.
2. **True End-to-End Pipeline Latency Measurement (no linear approximation):** Measures actual wall-clock latency on `NVIDIA GeForce RTX 5060 Ti` including raw text preprocessing (`PyVi`), tokenization (`PhoBERT` and conditional `XLM-R` SentencePiece), routing decisions, and conditional Stage-2 GPU forward passes in both:
   - Single-request streaming mode (`batch_size = 1`, 500 consecutive TEST comments; mean, p50, p95, p99 ms/comment), and
   - Batched production mode (`batch_size = 64` Stage 1, dynamic batching of only escalated items at `batch_size = 32` for Stage 2 over all 2,122 TEST comments), broken down into CPU tokenization/preprocessing vs. GPU forward time.
3. **Balanced 3-Way Trade-Off Analysis (`Macro-F1` vs. `Calibration ECE/Brier/NLL` vs. `Compute Cost`):** Compares `online_entropy_devfitT`, `online_entropy_softT2`, `online_maxprob_replace`, `online_entropy_uncal`, `online_random`, `phobert_linear`, `phobert_pac`, `student_kd`, `xlmr_large_linear`, and `full_ensemble` with paired 5,000-replicate cluster bootstrap 95% CIs on BOTH Macro-F1 and `ECE-15`, plus full-range `AURC@[0.0, 1.0]` alongside `pAURC@[0.5, 1.0]` for selective abstention (explicitly labeled as selective retained-subset Macro-F1, not full human+AI accuracy).
4. **Matched Factorial Auxiliary Control on `SEAHateCheck-vi`:** Evaluates all 18 matched `ViHSD` checkpoints (`M0`, `MT`, `MS`, `MTS`, `TPerm`, `SRand` x seeds `42, 2024, 3407` — identical `JournalPAC` multitask graph and `ViHSD` training pool) on `SEAHateCheck-vi` (3,165 verified cases), `ViCTSD TEST`, and `ViCorpReviews TEST` to isolate whether auxiliary target/span losses causally shift functional accuracy relative to `M0` and content controls (`TPerm`, `SRand`).

## 2. Critical Disclosure (No Independent Holdout Re-Claim)

`ViCorpReviews TEST` (2,122 rows) and `ViCTSD TEST` (1,000 rows) were already evaluated in Protocol 18. Therefore, all Protocol 19 evaluations on these splits are **post-hoc technical verifications and mechanism controls**, NOT a fresh unseen holdout confirmation. No hyperparameters, thresholds, or architectures are tuned on TEST; all thresholds and temperatures are determined mechanically from DEV quantiles/NLL. Output files enforce strict non-overwrite immutability.
