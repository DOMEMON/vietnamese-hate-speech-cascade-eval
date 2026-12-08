# Protocol 18: Calibrated Selective Cascading and Multi-Ontology Confirmation V1

- **Protocol ID:** `calibrated_cascade_and_multicorpus_v1_20261123`
- **Date:** 2026-11-23 (UTC+7)
- **Config:** `configs/calibrated_cascade_v1.json`
- **Evaluator:** `tools/evaluate_calibrated_cascade_20261123.py`
- **Audit Output:** `audits/calibrated_cascade_analysis_20261123`

## 1. Objective and Research Questions

Following 87 supervised full runs establishing that single-encoder classification heads, auxiliary losses, contrastive queues, TAPT, ordinal CORN, and fixed output-KD plateau around 0.782-0.784 Macro-F1 on native ViCorpReviews DEV (with `OFFENSIVE` F1 around 0.617 despite balanced `OFFENSIVE`/`HATE` support), this protocol locks and evaluates a system- and evaluation-level journal contribution:

1. **RQ1 (Calibrated Selective Cascading vs. Single Models and Standard Replacement Cascades):** Does an **Entropy-Gated Temperature-Softened Selective Fusion Cascade** (`PhoBERT-linear` Stage 1 -> `XLM-R-large` Stage 2 softened at canonical $T_2=2.0$ or DEV-fitted $(T_1, T_2)$ on the top-$k\%$ highest-entropy examples, locked at $k \in \{10\%, 20\%\}$) improve Macro-F1 and class balance over single encoders, output-KD students, random routing, and standard confidence-replacement cascades (Varshney & Baral 2022 / FrugalGPT style) on both official DEV and held-out official TEST while saving 80%-90% of Stage-2 calls?
2. **RQ2 (Selective Abstention and Risk-Coverage Pareto):** How effectively does combining Stage-1/Stage-2 post-fusion entropy with cross-backbone disagreement capture classification errors under human-in-the-loop deferral budgets (5%-30% abstention, measured via Risk-Coverage curves and AURC)?
3. **RQ3 (Cross-Corpus Ontology Divergence):** When transferring models across `ViHSD` (social media, target-conditioned hate), `ViCorpReviews` (workplace reviews, severity-based hate), and `ViCTSD` (news comments, binary toxicity), how much performance loss is attributable to binary harmful detection versus `OFFENSIVE <-> HATE` ontology boundary conflict?
4. **RQ4 (Functional Linguistic Behavior on `SEAHateCheck-vi`):** Which functional phenomena (22 categories across 3,165 human-verified quality cases and 10,319 full instantiated cases) benefit from target/span supervision (`ViHSD-MTS`) versus workplace context/cascade (`ViCorp-Cascade`), and where do current encoders systematically fail?

## 2. Frozen Checkpoints and Pre-Test Locking Rules

- **No new training or checkpoint re-selection:** All evaluated models use the exact dev-selected checkpoints already locked in:
  - `experiments/full_data_benchmark_v1` (`phobert_linear`, `phobert_pac`, `xlmr_large_linear`, seeds `42, 2024, 3407`)
  - `experiments/distillation_v1` (`student_kd`, seeds `42, 2024, 3407`)
  - `experiments/full_dev_v1` (`pac`, `multitask`, `target_attention`, seeds `42, 2024, 3407`)
- **Zero test tuning:** Routing budgets ($k=10\%$ and $k=20\%$), routing criteria (Shannon entropy of Stage-1 probabilities), canonical softening temperature ($T_2=2.0$, matching Protocol 17's frozen distillation temperature), and DEV-fitted temperatures (fit strictly on DEV NLL, applied out-of-sample to TEST) are frozen before scoring `hsd_dataset_test.csv` or `ViCTSD_test.csv`.
- **Disclosures:**
  - `ViCorpReviews` official DEV (2,120 rows) was used across earlier development stages; `ViCorpReviews` official TEST (2,122 rows) is scored here for the first and only time under this locked protocol.
  - `ViHSD` official TEST (6,680 full rows / 5,702 no-overlap rows) had historical exposure during the conference phase and is reported with explicit disclosure and no-overlap diagnostic separation.
  - No raw dataset text is exported in any audit artifact.
