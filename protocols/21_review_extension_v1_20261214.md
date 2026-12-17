# Review extension: ViCorpReviews, 14 December 2026

## P21/P22: supplementary development fits, not a new test

- Freeze before any full fit. Prior P16 and P20 remain immutable. Use the
  P20 input manifest to verify all nine selected P16 weights and DEV outputs.
  P09 contributes ViSoBERT input tensors and tokenizer provenance only, not
  scores or fine-tuned weights. Clone only audited TRAIN and DEV, verify row
  order, labels, disjoint groups and previous tokenizer collision audit.
  Do not open TEST in this queue. No new examples or annotations.
- Fixed 11 new fits: first ViSoBERT masked mean + linear for 42, 2024, 3407,
  1234, 5678; then for each of 1234 and 5678 run PhoBERT mean + linear,
  adapted PhoBERT PAC and XLM-R-large mean + linear. Report these plus nine
  P16 fits as five paired seeds; keep the original three separately visible.
  No seed replacement, early stopping, model selection on TEST or extra tuning.
- P16 training objective and schedule unchanged: same 16,913/2,120 rows,
  five epochs, earliest maximum DEV Macro-F1; length 256, raw for ViSoBERT
  (uitnlp/visobert 196a62afad9cbe4f52a54aabad828b13f0eec59a) and XLM-R,
  segmented for PhoBERT. Batch 2 x 8 except XLM-R 1 x 16. Group-weighted
  CB-DRW beta .9999 from epoch 4; symmetric R-Drop 1; dropout .2; AdamW
  2e-5/5e-4, decay .01, warmup .1. Deterministic eager, bf16, TF32 off.
  Changing backbone includes tokenization/pretraining, not just architecture.
- Preserve old file hashes: use versioned P16 worker and supervisor derivatives,
  checking the optimizer loop for parity. Bind source hashes, inputs, software
  and GPU before smoke. No network. Smoke all four arms (32/12, one weighted
  epoch), plus fresh repeat and interrupted/resumed equality on the new arm.
  Verify prior P16 recovery evidence for the three unchanged arms. Do not
  interpret smoke F1. Block full fits unless all smoke checks pass.
- Bounds: one worker, 96 cumulative worker-hours including retries and at most
  one hour of smoke, 24 h per attempt; 10 GiB free VRAM and 30 GiB disk reserve.
  Checkpoints at 200 updates, epoch and pause boundaries. Retain best weights
  and DEV outputs; reclaim only this run's superseded weights and completed
  optimizer state after validation. Smoke weights are temporary. See
  tools.run_review_extension actions prepare, run, status, pause, resume.
  Wait for paused before shutdown. Restart after abrupt shutdown may replay
  updates. No automatic TEST evaluation, paper changes or remote publication.

## P23/P24: prespecified analysis after selection

- Freeze all 20 model identities, predictions, DEV temperatures, operating
  points and scoring code before any TEST inference. Reuse P20 scalar fits
  and argmax, uncalibrated normalized stage-one entropy, DEV budgets 10/20/30%
  (20 primary), T1 on all first-stage outputs, T2 on the second stage.
  Match hard replacement and 50:50 soft probability fusion on the same mask.
  Compare with full fusion, calibrated singles and P20 matched random routing.
  Separately replace the gate with adapted PAC at its own DEV 20% threshold.
- Measure batch-one wall latency on fixed DEV inputs including preprocessing,
  conditional raw-text tokenization, synchronized inference, temperature
  scaling and final decision. Check online/offline parity first. Warm up,
  rotate order, repeat; mean, median, p95/p99, throughput, peak memory,
  parameters and actual calls. P19 partial calibration timings are historical.
- Report paired deltas, mean/sample SD, class F1/recall, CLEAN false positives,
  changed predictions, rescues and harms per 100 calls, ECE-15, Brier, NLL
  and AURC including PAC. Use 5,000 paired cluster bootstrap draws as in P20,
  with variable seed count and three classes. Separate uncertainty in seeds
  from that in comments. Include no-escalation single-model comparisons.
- Interpret as cost/accuracy/calibration trade-offs, not a superiority claim.
  Repeated use of DEV and previous TEST exposure (P18 onward) remain; two
  extra seeds do not restore a prospective holdout. ViHateT5 and distilled
  students are not newly fitted five-seed baselines.
