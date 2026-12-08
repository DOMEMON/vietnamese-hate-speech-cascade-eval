# G1: Native ViCorpReviews Reference Calibration

Frozen before results, 2026-11-03. User authorized proceeding after reading the
author-provided paper. This is a NEW finite development budget, not an extension
of the exhausted Stage C allowance. No G2/G3 jobs are authorized by this queue.

## Questions And Contrasts

- A0: original PhoBERT-base masked-mean + linear, five fixed epochs, R-Drop +
  CB-DRW. Replay in this versioned trainer, not resume an old final checkpoint.
- A1: same recipe, maximum 15 epochs, dev Macro-F1 early stopping, patience 3.
- A2: same horizon/early stopping, unweighted CE, R-Drop coefficient zero.
  Average CE across TWO stochastic forwards, and still compute zero-weight KL,
  to keep forward/backward graph and dropout RNG consumption comparable.
- Paired seeds: 42, 2024, 3407. Order: seed outer, A0/A1/A2 inner. Nine full runs.
- A1-A0 is a budget/schedule/selection-policy contrast, NOT a pure epoch effect.
- A2-A1 is a combined weighting/regularization contrast, NOT isolated CB or
  R-Drop ablation. A2 is NOT an exact reproduction of the dataset paper.

## Frozen Inputs And Optimization

Clone the existing guarded 16,913 train / 2,120 dev model tensors and minimal
row/group/gold metadata into data/processed/reference_calibration_v1. Verify
labels, ordering, tensor equality, connected-group disjointness and model-input
disjointness. Keep hashes of source and clone. No raw or canonical data edits,
no relabeling, no human-review training, no test loading/inference. Reuse the
historical split protection manifest; do not reopen test to repeat that audit.

Use the pinned original PhoBERT-base encoder, NOT a TAPT checkpoint. Preserve
reference max_length 256, dropout .2, batch 2, accumulation 8, eval batch 4,
encoder LR 2e-5, head LR 5e-4, AdamW decay .01, warmup .1, bf16 and gradient
checkpointing. Scheduler horizon is five epochs for A0 and 15 for A1/A2.
CB effective-number beta .9999 activates at absolute epoch 4 in A0/A1; never in A2.
Select strict maximum dev Macro-F1, min_delta zero; ties retain earliest epoch
and count as a non-improving epoch. Stop A1/A2 after three consecutive such
epochs. Report actual and selected epochs; scheduler need not reach zero.

## Execution Gates And Budget

1. Unit tests and provenance/preflight checks.
2. Real-model smoke of all three arms: 32 train / 12 dev rows, four epochs;
   this exercises the epoch-4 weighting switch. Smoke results are NOT research
   metrics. Same deterministic stratified subset in every arm.
3. Interrupted A1 smoke at optimizer update 1, then resume. Require exactly
   matching selected model state, predictions and epoch metrics to continuous
   A1 smoke; metadata/RNG/optimizer/scheduler and early-stop history are restored.
4. Record measured smoke latency and peak VRAM. Queue only after all gates pass.
5. Maximum nine full slots, 72 cumulative worker-hours including smoke and
   resumed attempts, at most ten hours per worker invocation. Time-budget or
   user stop saves at an optimizer boundary and pauses; no unbounded retries.
   72 hours is a safety ceiling, NOT an ETA. A new invocation does not reset
   cumulative budget. Unexpected worker failure stops the queue.
6. Require >=30 GiB disk, >=4 GiB free CUDA, >=3 GiB free RAM at job start.
   One journal GPU worker at a time. No global environment changes.

Save rolling optimizer/RNG checkpoints each 100 updates and at every epoch;
cooperative STOP_REQUESTED saves at the next optimizer boundary. Abrupt power
loss can replay up to 99 updates. Selected model files are epoch-addressed so
a crash between selection and rolling-checkpoint commit cannot overwrite the
previous checkpoint's chosen model. Do not delete historical artifacts.

## Analysis And Closure

Recompute prediction metrics, require complete paired seed sets, sample SD,
class F1/recall, CLEAN false-positive rate, CLEAN/OFF and OFF/HATE confusions,
best/actual epochs, initialization hashes, wall time and peak CUDA usage.
Also report ordinary 15-bin ECE, multiclass Brier and NLL without fitting
calibration on dev. These are diagnostics, not alternate selection objectives.
Three seeds are exploratory, not statistical proof or a new held-out test.

Practical screen for considering a changed reference: paired mean MF1 gain
>=.005 and >=2/3 seed wins, no mean OFF/HATE recall drop >.01 and no CLEAN FPR
increase >.005. If no clear gain, retain A0 as the frozen historical reference
for causal continuity, while reporting the simpler A2 control and its costs.
Do not claim no difference from a failed screen. After nine runs, close G1 and
review results; do not automatically launch ordinal models, new seeds or sweeps.
Published Table VII points remain contextual, not matched head-to-head scores.

## Launch And Pause

- Prepare: `.venv\Scripts\python.exe tools\run_reference_calibration.py prepare`
- Smoke: `.venv\Scripts\python.exe tools\run_reference_calibration.py smoke`
- Full/resume: `START_REFERENCE_CALIBRATION.cmd`
- Pause: `.venv\Scripts\python.exe tools\run_reference_calibration.py pause`
- Status: `.venv\Scripts\python.exe tools\run_reference_calibration.py status`

The start command clears only this suite's stop marker. Wait for queue status
`paused` before a planned shutdown. Raw data/test never participate in these
commands. Source/config/protocol edits after locking require a new version.
