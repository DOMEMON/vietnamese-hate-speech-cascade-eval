# Annotation Content Controls V1

Authorized for implementation/run by the user on 11 October 2026.
This protocol supersedes the design-only status of the earlier DRAFT;
the draft remains a historical record. Configuration, code and data hashes
are sealed in the suite lock after preparation and before long training.

## Question And Runs

Do correct target/span annotations help beyond class-correlated availability
and extra auxiliary-loss exposure? Main task is guarded ViHSD primary dev;
test is not loaded. Results remain exploratory development evidence.

Two new arms, each seeds 42, 2024, 3407, in this fixed order:

- tperm: original spans; permute full target vectors inside the same main
  class and per-target availability pattern, intervention RNG seed 111017.
- srand: original targets; uniformly choose the same number of positive
  span tokens per row among valid aligned tokens, intervention RNG seed 111019.

Both weights remain target=0.2, span=0.1. Controls use one intervention per
arm shared across training seeds. Missing labels remain -100. Empty, full,
unusable and unchanged annotations are counted, not silently excluded.
Permutation may retain identical vectors; effective content changes are reported.
Random span control preserves counts/availability, not phrase contiguity.

## Isolation And Matched Execution

Copy all four train/dev views and all required encoded tensors into
data/processed/content_controls_v1. Change only auxiliary training tensors;
dev inputs/gold remain equal. Original data, preprocessing, caches and trainer
are preserved. No inference receives auxiliary gold or availability as input.

src/train_content.py installs a scoped loader in the existing full trainer
and extends its code identity. The optimization loop, model, initialization,
sampler, dropout, schedule, five-epoch budget and checkpoint selection are
the frozen src/train_full.py implementation. Source and derived tensors
are verified before loading; tensors then remain in process memory.

The loader selects the corresponding rows for smoke runs from full derived
tensors. Original/smoke span-positive weights and annotation availability
must match their unmodified references, except actual label content.

## Readiness Gates

1. Verify historical input hashes, original tensor identity and invariant
   fields. Unit-test train-only scope, masks, marginals, positive counts,
   deterministic intervention, unchanged global RNG and unchanged gold.
2. Preflight GPU/disk resources, bundle hashes, train/dev disjoint groups and
   exact reference compatibility; seal suite_lock.json.
3. Real-PhoBERT smoke: bridge (unaltered annotation), tperm, srand, seed 42.
   Bridge must reproduce the old MTS smoke predictions, selected parameters,
   loss history and scores exactly. Failed equivalence stops the long queue.
4. Verify complete smoke summary matches the lock before detached launch.

Reference reuse: four arms M0/MT/MS/MTS from the verified factorial analysis;
all reference artifacts are rehashed. Hash changes, environment changes or
bridge mismatch invalidate automatic reuse. Historical training outputs are
never overwritten.

## Evaluation And Recovery

Select best checkpoint by primary dev Macro-F1 within five epochs. Report
per-class precision/recall/F1, mean/sample SD and all paired seed differences.
Primary development contrasts: true MTS minus tperm; true MTS minus srand.
Also report tperm versus no-target MS and srand versus no-span MT.
Random supervision can alter loss difficulty; do not call degradation causal
proof of semantic understanding. Three seeds do not support a significance claim.

Checkpoints retain optimizer, scheduler, scaler and Python/NumPy/Torch/CUDA
RNG every 100 updates. Detached sequential queue uses existing completed-run
verification and resumes unfinished work. Windows automatic sleep is inhibited
while the queue runs; manual shutdown/power loss is outside this mechanism.
Progress and summaries identify dev scores and never label them test results.

Native auxiliary evaluation and ViCorpReviews preparation use separate tools
and outputs. They may run before this GPU queue, or CPU-only during it, without
altering its frozen training inputs.
