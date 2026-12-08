# ViCorpReviews Native Development Training V1

Authorized by the user on 12 October 2026. Six fresh native runs, M0 and MS
with paired seeds 42, 2024, 3407. This is adaptation to ViCorpReviews using its
provided native categories, not zero-shot transfer or joint-corpus training.
No test labels, test spans or test model inference are used in this stage.

## Question And Matched Controls

Does conservative span supervision improve native workplace-review
classification and evidence localization beyond the same classification graph?

M0/MS both instantiate frozen JournalPAC variant=multitask, including the same
unused target heads. Target labels remain -100 and target loss weight is zero.
M0 span weight=0; MS span weight=0.1. All other training settings, model
initialization, data order, graph/dropout, tokenizer and checkpoint selection match.
Unused heads remain present for parameter and RNG comparability.

Initialize both arms from the same pinned original PhoBERT-base revision
c1e37c5c86f918761049cef6fa216b4779d0d01d. No trained ViHSD checkpoints or scores
are reused as native baselines. Metadata records original encoder hashes.

## Data And Privacy

Reuse verified private preparation vicorpreviews_v1: 16,913 train and all 2,120
official dev rows, labels CLEAN=0/OFFENSIVE=1/HATE=2. Clone into the independent
vicorpreviews_native_v1 namespace and add connected-component group IDs using
receipt near-duplicate edges and equal segmented-input groups. No further train
or dev removal, no label repair, no invented targets, no company/reviewer metadata
as input. Verify train/dev component disjointness before any run.

Original sources, raw snapshots and preparation are hashed and preserved.
Raw test is never parsed during preparation/training here; only source SHA-256
is checked against the earlier hygiene receipt. The earlier preparation used
test review text solely for overlap prevention. No derived test view is created.
Data and linkable prediction IDs/offsets remain private; no redistribution.

Unique verbatim phrases produce derived raw offsets. Unmatched/repeated/duplicate
phrases and missing fields remain unknown and mask whole-row span loss. Empty []
is observed negative supervision, not missing. Frozen alignment masks unsupported
segmentation and all-positive evidence lost to truncation, while retaining main
classification labels. Full raw gold survives for evaluation when uniquely known.

## Budget And Selection

Fixed max_length=256, five epochs, batch=2, accumulation=8, evaluation batch=4.
Encoder LR 2e-5, heads LR 5e-4, AdamW weight decay 0.01, warmup 0.1, linear
schedule, dropout 0.2, CNN kernels 1/2/3/5 with 128 filters. Frozen main CB-DRW
beta=0.9999 starts at epoch4; R-Drop alpha=1.0. BF16 and gradient checkpointing.
Class counts and capped span positive weight (cap10) are derived from train only.
No augmentation, resampling, threshold tuning, early stopping or epoch extension.

Select best checkpoint by native primary-dev Macro-F1, strict improvement with
earliest tie retained. Save all five epoch scores and selected dev predictions.
Queue order: M0/42, MS/42, M0/2024, MS/2024, M0/3407, MS/3407. Summaries updated
after each validated run; do not compare partial seed means as final evidence.

## Metrics

Report native primary Macro-F1, accuracy, per-class precision/recall/F1, confusion
matrices, OFF/HATE to CLEAN and CLEAN to harmful. Show three-seed means/sample SD
and all paired differences. Dev was used for selection; results are exploratory.
No statistical superiority or cross-domain ontology equivalence is assumed.

Auxiliary subword scores retain their explicit diagnostic label. Selected weights
also export all official-dev span predictions with IDs/character offsets only.
Report raw-character set Dice both-empty=1 and 0, positive-gold-only agreement,
empty-gold false positives, any-positive recall and coverage. Gold-unknown and
projection-failure rows are explicit; neither becomes empty gold/prediction.
Keep full gold beyond truncation and do not fill raw whitespace gaps. Scores on
supported uniquely aligned phrases are subset-scoped and not asserted to equal
an official ViCorpReviews span benchmark. M0 span head is unsupervised diagnostic.

## Gates And Recovery

Before long runs: CPU tests for native labels/masks, missing-vs-empty metrics,
group transitivity/disjointness, train/dev-only loading, tensor identity and smoke
selection; verified full-data census; pinned resources; frozen code/config/data
lock; GPU/disk preflight; real-PhoBERT M0/MS smoke on 24 train/12 dev, one epoch.
Both smoke arms must share parameter counts, subset fingerprints, class counts,
span weights and data; only span loss coefficient differs. Smoke scores are not
research results. Check optimizer/RNG checkpoint identity and valid exports.

Use a native trainer version based on the frozen full trainer's optimization loop,
reusing model, loss, epoch sampler, autocast, atomic saves and RNG helpers. The
native version permits absent target supervision honestly and loads no target-dev
view; original training code/cache/results remain unchanged.

Save full optimizer/scheduler/scaler/RNG every 100 updates and at epoch boundaries.
Detached sequential queue prevents automatic Windows sleep, resumes interrupted
runs, revalidates immutable input hashes and blocks duplicate GPU queues. Sleep
prevention does not protect against manual shutdown or power loss.

After completion: analyze paired errors and span coverage, then decide whether
annotation/loss diagnostics justify a candidate method. Human error review is
still pending and is not automatically filled by this training suite.
