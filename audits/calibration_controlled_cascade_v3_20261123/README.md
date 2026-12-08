# Protocol 20 (V3) Audit: Calibration-Controlled Factorial Ablation (`Temperature Scaling` × `Fusion Rule`)

- **Protocol ID:** `calibration_controlled_cascade_v3_20261123`
- **Protocol:** `protocols/20_calibration_controlled_cascade_v3_20261123.md`
- **Config:** `configs/calibration_controlled_cascade_v3.json`
- **Evaluator:** `tools/evaluate_calibration_controlled_cascade_v3_20261123.py` (strict write-once guard)
- **Unit Tests:** `tests/test_calibration_controlled_cascade_v3_20261123.py`
- **Research Note:** `docs/research/49_CALIBRATION_CONTROLLED_CASCADE_V3_20261123.md`

## Scope Disclosure

- **Post-hoc controlled mechanism ablation:** `ViCorpReviews TEST` (2,122 rows) was previously evaluated in Protocol 18. Protocol 20 leaves Protocols 18 and 19 completely untouched and performs zero new training; all scalar temperatures and thresholds are computed strictly on `ViCorpReviews DEV`.
- **Zero raw text exported:** Verified by unit test across all CSVs and Excel sheets.

## Contents

- `analysis.json`: Full 20-arm table, 13 paired 4-metric cluster bootstrap contrasts (`Macro-F1`, `ECE-15`, `Brier`, `NLL`), calibrated `AURC@[0,1]` / `pAURC@[0.5,1]` & online deferral (`tau20` and `tau30`), and SHA-256 hashes.
- `Calibration_Controlled_Cascade_V3_20261123.xlsx`: 3-sheet evidence workbook matching:
  - `cal_controlled_arms.csv`
  - `cal_controlled_contrasts.csv`
  - `cal_abstention_summary.csv`
