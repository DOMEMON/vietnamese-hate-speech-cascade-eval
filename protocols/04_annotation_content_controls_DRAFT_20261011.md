# Annotation-Content Controls: Draft, Not A Locked Training Protocol

Date: 11 October 2026. Status: design proposal following the completed loss
factorial. No training job, new processed view or corrupted annotation was
created by this document. Final config, implementation, data hashes and smoke
validation are still required before execution.

## Question

Does true target/span content help beyond class-correlated annotation
availability and extra auxiliary-loss exposure in the frozen multitask graph?

The primary development set has already informed this question. Results on it
will be exploratory, not independent confirmation.

## Two New Arms

| Arm | Target supervision | Span supervision | Loss weights |
|---|---|---|---|
| MTS-Tperm | Train-only within-main-class vector permutation | Original | 0.2 / 0.1 |
| MTS-Srand | Original | Train-only count-/availability-matched random token masks | 0.2 / 0.1 |

Proposed development seeds: 42, 2024, 3407. Six new runs. Existing MTS is the
true-annotation reference, M0 the no-aux reference, MS the no-target reference
for MTS-Tperm, and MT the no-span reference for MTS-Srand.

Reuse is conditional, NOT automatic. If adapter/code changes affect training
order, tensors, tokenization, RNG, initialization or selection, add bridge runs
and rerun matched references under a new suite as necessary.

## Immutable Inputs And Train-Only Intervention

Copy the required verified train/dev view manifests and/or encoded tensors to a
new content-control directory. Preserve the raw snapshots, original processed
views, caches and all old outputs. Never modify a historical cache in place.

Main labels, raw/model text, row/group IDs, corpus exposure, all validation views
and test lock remain unchanged. Corrupt only training auxiliary labels in a
separate derived view/tensor adapter. Dev predictions always use the original
native gold. No test file may be passed to the control builder or evaluator.

### Target Permutation

- Permute the whole five-target state vector among training rows within the
  same main class and exact per-target availability pattern. Missing entries
  stay missing; never turn -100 into NORMAL.
- Freeze a separate permutation RNG seed before long runs. Training RNG must
  not be consumed by building controls. Use one fixed intervention across
  training seeds to isolate ordinary training-seed variation.
- Preserve target/severity marginals and mask counts per stratum exactly.
  Report singleton strata, unchanged vectors, unavoidable duplicates, class
  distributions and how much annotation-content correspondence was broken.
- Do not claim a perfectly uninformative control: within-class targets can
  remain predictive of the main label, and some strata cannot be altered.

### Random Span Masks

- Work only on already valid aligned training token labels. Keep padding,
  special-token, truncation/unknown and failed-alignment -100 positions intact.
- For each usable row, randomize positive positions among valid tokens while
  retaining the exact number of positive labels and valid labels. All-zero and
  all-positive rows remain unchanged; report them and original/random overlap.
- Preserve availability, row-level loss support and class-conditioned counts.
  Do not reinterpret partially unmatched raw annotations as all-negative.
- The intervention does not preserve contiguity/phrase structure by default.
  Report that limitation. A block-structure control is an additional question,
  not a hidden change to this initial arm.
- Never use token importance, model confidence, dev errors or test contents to
  choose the random positive positions.

## Matched Training And Validation Gates

Keep the same graph, initialization, tensor shapes, forward/dropout calls,
sampler order, CB-DRW/R-Drop, learning rates, batch/accumulation, five epochs and
primary-dev checkpoint selection. Auxiliary corruption necessarily changes
gradients; compare loss scale and auxiliary task difficulty without calling
them matched automatically.

Before launch:

1. Unit-test exact preservation of row IDs/main labels/text, target marginals,
   missingness and span-positive counts. Reject protected split names/paths.
2. Hash source and copied views/tensors before and after transformation; write
   train-only intervention seeds, counts and transformations into a manifest.
3. Test forward graph, parameter initialization, training RNG consumption and
   batch order with a tiny encoder. Confirm no auxiliary gold enters main input.
4. Run real-PhoBERT smoke checks on a small train/dev subset. Confirm masks and
   losses are finite and labels remain original at evaluation.
5. Validate historical-reference compatibility, disk/GPU resources and queue
   exclusivity. Freeze the resulting config/code/data manifest before long runs.

## Analysis And Decision

Primary exploratory contrasts: MTS versus MTS-Tperm and MTS versus MTS-Srand.
Also compare each corrupted arm to its corresponding missing-task arm. Report
all seeds, means/sample SD, OFF/HATE precision/recall/F1 and CLEAN false positives,
not only Macro-F1. Report the intervention's effective corruption strength.

True labels outperforming corrupted labels is consistent with content utility,
not definitive proof of semantic reasoning: random labels can alter loss
difficulty and cause harmful gradients. Similar scores require checking weak
permutation/corruption before concluding annotations are useless.

- Content utility survives useful controls: retain the supervision branch and
  prioritize guarded ViCorpReviews feasibility/native metrics.
- Controls recover the gain: investigate availability/loss exposure; do not
  claim target-evidence semantics as the cause. Consider budget-matched masking
  as a separately locked follow-up.
- Genuine losses are useful but combination varies: use training-only gradient
  probes before proposing interference mitigation. A negative interaction on
  dev alone is not a gradient-conflict measurement.

No significance/novelty/generalization claim follows from these three-seed
development controls. Final candidate and independent evaluation require a
separate locked confirmation protocol.
