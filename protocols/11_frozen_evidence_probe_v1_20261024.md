# Frozen Evidence Readout Probe

24 October2026. Prospective protocol approved by the user's request to proceed.
Question: do predicted span locations carry usable extra information for a linear
readout of already-trained LS representations? This screens feature information;
it does not estimate the effect of end-to-end evidence-conditioned fine-tuning.

## Sources And Scope

Read selected LS checkpoints for seeds42/2024/3407 from linear_span_v1, with the
same16913 native ViCorpReviews train and2120 dev rows. Original encoders were
selected on this dev set; this probe is exploratory, not independent confirmation.
Read existing snapshots/tensors. All new features/heads live in a new namespace.
No raw-data transformation, test reading/inference, new backbone or full encoder
fine-tuning. The45 completed full runs remain45. Count9 full-cohort linear head
fits separately, plus smoke/recovery fits and any interrupted work in the ledger.

## Frozen Features

Use encoder and span head in eval/inference mode with every parameter frozen.
Extract all arms in the same forward, BF16 source recipe, batch4. Check selected
weights before/after extraction and reproduce original head dev probabilities
(absolute tolerance1e-6 and identical argmax) against saved source predictions.
Global pooling includes nonpadding BOS/EOS, as in LS. Local pools exclude only
BOS/EOS/PAD, keeping UNK as a text token. Pool in float32. If there is no valid
text or normalized evidence mass is zero, use the global representation.

- uniform: concatenate global mean with valid-text uniform mean.
- evidence: concatenate global mean with a local mean weighted by predicted
  positive-span probabilities, normalized within the valid text positions.
- shuffled: same distribution of predicted weights, deterministically permuted
  over valid positions within each comment. Dedicated row/seed RNG, independent
  of batch boundaries and global RNG. Force a nonidentity permutation when the
  draw is identity and there are at least2 positions; report singleton/fallbacks.

No gold span, gold class, native category or missing-annotation flag enters
pooling. Gold class is used only to fit/evaluate heads. No head gradient can
reach the cached features or the source encoder/span head.

## Matched Heads

All three arms have2H inputs and the same multinomial logistic readout. Fit a
single channel-wise mean/scale on global TRAIN features, and apply it identically
to both feature blocks in every arm. Zero-variance scale becomes1. No dev fit.
Use sklearn LogisticRegression: L2, C1, lbfgs, max_iter500, tol1e-4,
class_weightNone, random_state0, warm_startFalse; fixed BLAS thread limit4.
Same zero initialization, all train rows, no dropout, R-Drop, DRW or epoch/dev
selection for the readout. These differences from the original LS training
recipe apply to every probe and prohibit causal original-head comparisons.
No hyperparameter search. A convergence warning makes the screen inconclusive;
do not extend iterations/retry settings automatically. Per-head wall limit300s.

## Budget And Stop

Three source checkpoints, three readouts each. Total7200 worker-seconds including
smoke/recovery/failed work; excludes supervisor hashing. No automatic full tuning.
Preflight source hashes/cohort/resources, unit tests, real-model smoke of all
three arms, frozen-state checks and a genuine feature stop/resume equality test
must pass first. Save feature chunks atomically (128rows; smoke8), and hash each
chunk. Resume validates completed chunks and completed heads before skipping.
STOP_REQUESTED saves a partial feature chunk and exits75. A paused LBFGS fit may
be terminated and refitted from its zero start; frozen features and completed
heads are retained. This is not optimizer-state continuation of LBFGS.
Budget uses monotonic worker time. After an unexpected supervisor interruption,
charge its last recorded active time plus10seconds, not time while the PC was off.
Prevent system sleep while active; do not interfere with unrelated Python apps.

## Fixed Decision

Report all seeds, class metrics, CLEAN FPR, optimizer convergence, projection-free
token masks, source reproduction, time/memory and source-selection limitations.
The evidence arm must beat BOTH uniform and shuffled: mean Macro-F1 delta>=0.005,
wins>=2/3 seeds, mean OFF/HATE recall decreases<=0.01, CLEAN FPR increase<=0.005.
All heads must converge and all audits pass. This is a development screen, not
statistical significance. If it fails, close this frozen-readout evidence-pooling
branch in this project budget; do not add seeds/weights/probes automatically.
Failure does not prove end-to-end training could never help. A pass only motivates
a separate locked candidate/control/nearest-method protocol, with an explicit
budget reconciliation; it does not auto-launch the earlier nine-run draft.

## Persistent Error Review

Reproduce the21 historical native-dev prediction files (seven families x three
seeds) and persistent-error intersections before creating a new blinded panel.
Sample40 all21-wrong rows (14CLEAN/13OFFENSIVE/13HATE) plus20 all21-correct controls
(7/7/6), deterministic hash order, one connected input group per panel. Keep model
identity, selection strata and gold in a private key. Create separate reviewer
forms, never overwrite completed human fields or existing120-case forms. These
are deliberately enriched cases, not prevalence estimates; do not infer semantic
error causes or fill human annotations automatically.
