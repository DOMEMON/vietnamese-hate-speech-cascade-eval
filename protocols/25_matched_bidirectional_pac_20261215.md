# P25. Matched PAC transfer between ViHSD and ViCorpReviews

Declared 15 December 2026 after seeing P18, not an independent replication.
P21/P22 (11 supplementary fits) must finish first. P23 timing and P24
contrasts remain separate. No concurrent training, no change to those locks.
The follow-up is bounded to five additional PAC fits and DEV diagnostics.
No TEST inference or human data distribution is authorized by this runner.

## Question and prior evidence

Does the low OFFENSIVE F1 across both domains persist when using the same
architecture, training recipe and source-only selection rule? P18 already
contains both PAC directions, not just the asymmetric PAC/Linear contrast in
the manuscript. Both selected the first best source DEV Macro-F1. But ViHSD
used 128 positions and microbatch loss reduction; workplace used 256 and
effective-group reduction. Report old numbers as historical diagnostics only.

## Design fixed before the new runs

- Reuse verified workplace PAC models for seeds 42, 2024, 3407 (P16), 1234
  and 5678 (P21/22). Fit only the same five social models. No new head,
  threshold search, auxiliary loss, calibration, transfer tuning, or sweep.
- ViHSD: P02 guarded rows, 17,283 TRAIN (15,201/788/1,294) and 2,390 DEV
  (2,040/149/201). Re-encode existing PyVi strings at 256. Use only main
  labels. Work: original matched 16,913 TRAIN and 2,120 DEV. Verify original
  data hashes, identities, disjoint groups and effective input overlaps.
  No silent drops or replacements. Block cross-train/DEV input collisions.
- Preflight amendment, before any P25 smoke or training: the first CPU check
  stopped on nine distinct effective 256-token input hashes shared by ViHSD
  TRAIN and DEV; the three other TRAIN/DEV comparisons had zero. Preserve all
  DEV rows. Exclude whole affected social TRAIN groups, without inspecting labels
  to decide exclusions. Record counts before and after and recheck all four
  intersections. Original P02 rows and original P16 workplace fits are unchanged.
  Equal token IDs need not imply textual identity. No new TEST access.
  The preflight observed 93 directly matching TRAIN rows. Removing their
  87 groups excludes 96 rows, all CLEAN. Effective TRAIN is **17,187**
  (15,105/788/1,294), with zero remaining token-key intersections in the
  four TRAIN/DEV checks. Do not generalize this result to TEST.
- Same pinned PhoBERT-base, PAC masked CNN 1/2/3/5 plus tanh attention,
  concatenation and linear classifier. Same P16+P21 update, deterministic
  eager bf16, batch 2 x 8, dropout .2, AdamW 2e-5/5e-4, decay .01,
  warmup .1, R-Drop 1, CB beta .9999 from epoch 4. Compute weights on each
  source TRAIN only. Five epochs; earliest max **source** DEV Macro-F1
  independently per seed. No target evaluation before selection is frozen.
  Check the paired initialization fingerprints. Source sizes, class priors,
  realized update counts, annotation rules and text lengths can still differ.
- CPU checks and cache preparation can run first. GPU only if prior queue is
  complete (11/11), inactive, and resources suffice. Require real 32/12
  smoke, finite updates, reloaded best predictions, interrupted resume parity.
  One GPU worker at a time, 10 GiB free GPU, at least 30 GiB disk reserve,
  24 cumulative worker hours including smoke/retries, 6 h per fit attempt;
  pause on the next optimizer boundary. Revalidate completed fits on resume.

## Fixed analysis

- Evaluate all 10 frozen models on both DEVs. Four cells: Social->Social,
  Work->Social, Work->Work, Social->Work. Per destination, compare the cross
  model to that destination's native model on identical rows and seeds.
  Keep 3-seed historical and 5-seed matched results distinct.
- Native three-class argmax. For each seed save a 3x3 confusion matrix
  (gold rows; predicted columns; CLEAN, OFFENSIVE, HATE), row supports,
  row fractions, class precision/recall/F1 and Macro-F1. Distinguish OFF->HATE
  / all gold OFF from HATE->OFF / all gold HATE; also show OFF->CLEAN and
  HATE->CLEAN, and CLEAN false positives. Merge OFF/HATE after argmax for
  a secondary binary Macro-F1. Report mean and sample SD across seeds, not
  the F1 of a pooled matrix. Do not count five predictions as five comments.
- No unblinded TEST selection. A later, explicitly locked scoring step must
  verify the original P18 evaluation masks (ViHSD 5,702 of 6,680; ViCorpReviews
  2,122), input overlap under length 256 and checkpoint hashes before scoring.
  Record any residual collisions; preserve primary masks and predefine a
  sensitivity subset before reading outcomes. These TEST sets were previously
  evaluated. DEV is descriptive, not a substitute for that locked analysis.
- No causal attribution to annotation policy. A small independent dual-policy
  panel is a separate, human-only study (see research note 51). Do not alter
  native gold, train on panel labels, or expose restricted text publicly.
