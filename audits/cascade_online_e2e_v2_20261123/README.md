# Protocol 19 (V2) Audit: Online Fixed-Threshold Cascade, True End-to-End Latency & Matched Aux Controls

- **Protocol ID:** `cascade_online_e2e_and_aux_functional_v2_20261123`
- **Protocol:** `protocols/19_cascade_online_e2e_and_aux_functional_v2_20261123.md`
- **Config:** `configs/cascade_online_e2e_v2.json`
- **Evaluator:** `tools/evaluate_cascade_online_e2e_v2_20261123.py` (strict write-once guard)
- **Unit Tests:** `tests/test_cascade_online_e2e_v2_20261123.py`
- **Research Note:** `docs/research/48_ONLINE_CASCADE_E2E_AND_MATCHED_AUX_V2_20261123.md`

## Scope Disclosure

- **Post-hoc technical verification:** `ViCorpReviews TEST` (2,122 rows) and `ViCTSD TEST` (1,000 rows) were already opened in Protocol 18 (`audits/calibrated_cascade_analysis_20261123/`, kept untouched). Protocol 19 does NOT constitute a fresh unseen holdout confirmation.
- **No test tuning / no new training:** All scalar routing thresholds ($\tau_{10\%}, \tau_{20\%}, \gamma_{10\%}, \gamma_{20\%}$) and temperature parameters ($T_1, T_2$) are mechanically computed from `ViCorpReviews DEV` quantiles/NLL only.
- **Zero raw text exported:** No raw review or comment strings appear in `analysis.json`, CSVs, or `Cascade_Online_E2E_V2_20261123.xlsx`.

## Contents

- `analysis.json`: Full machine-readable results, SHA-256 input hashes, latency distributions, AURC/pAURC, paired F1 & ECE bootstrap CIs, and matched 18-checkpoint ViHSD auxiliary controls.
- `Cascade_Online_E2E_V2_20261123.xlsx`: 6-sheet evidence workbook matching the 6 CSV files:
  - `online_vicorp_test_arms.csv`
  - `online_ood_escalation_shift.csv`
  - `online_contrasts_f1_ece.csv`
  - `matched_aux_controls_summary.csv`
  - `matched_aux_paired_contrasts.csv`
  - `matched_aux_shc_22_funcs.csv`
