# Native Gradient Probe V1

Locked scope: 17 October 2026 (UTC+7), stage A of research plan 18. This is a
read-only diagnostic, not a new model, training run, or final evaluation.

## Question and Limits

Measure whether span positive weighting changes the size/direction of shared
encoder gradients relative to classification, and whether that pattern repeats
across the existing native M0/MS checkpoints. This cannot establish causality or
reconstruct training trajectories. M0 span heads were not supervised; their
probe gradients are counterfactual controls, not learned-rationale quality.

No optimizer step, clipping, test evaluation, raw dataset modification, new model
download, or automatic follow-on training. Maximum four GPU-hours INCLUDING smoke
and repeated attempts. One frozen panel selection. Partial/failed/inconclusive
results are retained. No replacing panels after inspecting outcomes.

## Inputs and Selection

Use all six selected native ViCorpReviews checkpoints, arms m0/ms and seeds
42/2024/3407. Verify their original metadata/config/code and selected-weight hashes.
Record selected epoch and whether that checkpoint had reached DRW epoch 4.
Different selected epochs remain descriptive comparisons, not paired snapshots.

Only load the prepared native TRAIN JSONL and TRAIN tensor bundle. The manifest
and bundle contain administrative metadata for dev, but no dev tensors, dev
examples, dev predictions or test records are loaded for this diagnostic.
The already-audited training membership/group guards remain unchanged.

Freeze two group-disjoint panels of at most 128 train examples each, seed 131027:

1. Distribution panel: hash-order groups, one hash-selected representative per
   group. This is group-uniform sampling, not an unbiased row-frequency estimate.
2. Diagnostic panel: exclude all distribution groups; round-robin existing
   class x token-span-availability strata (positive / empty / unavailable), using
   hash-order within each stratum. Never invent a missing stratum.

Record the full train and panel class/availability/length distributions, row IDs,
group IDs, positive/valid span-token counts, code/config/environment hashes, and
all checkpoint hashes before the first forward pass. Neither sampling nor masks
depend on model losses or predictions. Persist train-only manifests without raw
text; do not distribute restricted dataset derivatives publicly.

## Losses and Measurements

Physical batch 2; accumulation windows of 8 microbatches, with the final window
scaled by its actual number of microbatches, matching the frozen trainer. Compute
all counterfactual losses from the SAME two forward tensors per microbatch:

- Mean of main CE on two forwards, without class weights.
- Mean of main CE with train-only effective-number class weights (beta 0.9999).
- Mean of token span CE with positive weights 1 and 10 separately, preserving
  masked labels and PyTorch weighted-mean reduction exactly.
- Symmetric R-Drop KL, coefficient 1.0.

Use autograd.grad over the same named, trainable encoder parameters, before any
clipping. Log missing-gradient parameter count, zero norms, finite checks, and
cosines (null when either vector has zero norm). For each microbatch AND the
properly averaged gradient vector over an accumulation window, report:

- Norm of each loss gradient, plus span norms after coefficient 0.1.
- Main/span cosines for both class-weight and span-weight settings.
- Main/R-Drop cosine and span-to-main norm ratios.
- Main+R-Drop versus weighted span cosine, matching the main training objective.

Do not substitute mean microbatch cosines for accumulated-gradient cosine.
Counterfactual span coefficient 0.1 is logged even for M0, whose actual coefficient
was zero. Do not infer that M0 training received span gradients.

Use deterministic eval mode first; repeated logits must be identical and KL must
be numerically near zero. Then training/dropout mode, resetting reproducible RNG
by panel/window identity so checkpoint/weighting comparisons use matched draws.
Keep bf16 autocast and checkpointing from the original config. Actual prediction
statistics use the first forward; label them as eval or stochastic separately.
The second mode is a diagnostic simulation, not a resumed training trajectory.

Record class predictions, valid/positive span counts and per-row span precision,
recall, F1 where defined. These token-level panel diagnostics are not full native
character metrics. Never conflate unavailable span labels with clean empty spans.

## Gates, Recovery and Interpretation

CPU unit tests must cover deterministic/group-disjoint panels, split rejection,
zero-gradient cosines, masked losses, coefficient scaling, accumulation math,
and weights/RNG invariants. Before the full queue, run one real MS seed42 smoke
on the first 16 rows of each fixed panel in both modes. Check checkpoint reload,
finite gradients, eval consistency, and unchanged model state. Smoke is not a
benchmark score. Fail closed if memory, hashes, finiteness or invariants fail.

All outputs go to a new namespace. Persist one atomic record per accumulation
window, including RNG identity; resume only against the same lock/environment.
The wall-clock ledger counts each GPU-worker lifetime, including failed attempts;
it conservatively overcounts interruptions rather than silently resetting budget.
After exhaustion, mark partial_budget_exhausted and do not add more work.

One worker at a time; prevent Windows idle sleep only while running. Do not
override manual shutdown or change permanent power policy. Stop at first failed
unit or invariant; no automatic retries or extra seeds. Verify input hashes again
at completion. The full job also has a parent-enforced remaining-time deadline.

Generate aggregate loss/norm/conflict tables by checkpoint/panel/mode, retaining
raw window records. Any recurring signal in at least 2/3 MS seeds is a reason to
consider a ONE-factor experiment, not proof of causal interference. No signal is
also reportable. Human error review is a separate pending part of stage A; it is
not completed by these probes, and no semantic/ontology claim is authorized.

No baseline training is scheduled by this protocol. The proposed 12-run external
baseline package remains separate; full-training research budget remains 54.
