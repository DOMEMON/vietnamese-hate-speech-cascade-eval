# Full-data benchmark v1: ViCorp reference coverage

Date: 2026-11-06. Authorized by the user to prepare, test and run overnight.
This is a bounded development benchmark, NOT a novel-method claim, an extension
of the failed CORN queue, or final-test evaluation. Full data means eligible TRAIN.

## Questions and coverage

1. Does the inherited PAC graph add value over a simple PhoBERT mean+linear head?
2. Does a stronger pretrained encoder improve this fixed-recipe system benchmark?

G1 A0 (0.783494 dev mean) is mean+linear, not PAC. Its initialization/runtime and
microbatch-weighted reduction differ from the present strict runtime. G2 CE uses
no R-Drop/CB-DRW. Native M0 includes multitask query offsets. None is a substitute
for these matched arms. Reuse their audited cohort and cache, NOT their scores as
paired runs. Historical results remain unchanged and contextual only.

## Arms and budgets

- PhoBERT mean+linear; PhoBERT PAC; XLM-R-large mean+linear.
- Seeds 42, 2024, 3407; seed-major queue, three arms per seed; maximum 9 full fits.
- All: 5 epochs, earliest maximum dev Macro-F1 checkpoint, argmax, no threshold
  tuning, no early stopping, no augmentation, no span/target labels, no extra data.
- Encoder/head LR 2e-5 / 5e-4, AdamW weight decay .01, foreach=False, warmup .1,
  dropout .2, bf16 autocast with FP32 parameters and gradient checkpointing.
- R-Drop alpha 1, CB beta .9999, DRW starts epoch 4, counts from train only.
- Effective batch 16: PhoBERT microbatch 2 x accumulation 8; XLM-R microbatch 1 x
  accumulation 16 for 16GB VRAM. Weighted CE sums are divided by the weight sum
  of the ENTIRE accumulation group; symmetric KL by that group's sample count.
  This fixes dependence of class weighting on microbatch composition. It is a
  declared new common recipe, not an exact replay of G1.
- Eager attention, deterministic algorithms (errors, not warnings), TF32 off,
  private CPU head RNG seed+3571. Same pretrained encoder/order/RNG for the paired
  PhoBERT heads; different backbone initialization is not expected to hash alike.
- PAC reuses src/model.py JournalPAC variant=pac: attention tanh H->H/2->1,
  masked CNN kernels 1/2/3/5 with 128 filters each, raw concatenation, linear head.
  This is adapted PAC under journal data/recipe, not reproduction of old scores.
- XLM-R pinned c23d21b0620b635a76227c604d44e43a9f0ee389, MIT, downloaded
  safetensors/tokenizer/config only; no remote code or package/environment upgrade.
- 96 cumulative worker-hours including smoke/retries, <=24h per worker attempt;
  <=1h smoke. These are ceilings, not duration estimates. No automatic sweep,
  replacement model, added seed or continuation beyond nine run identities.
- Maintain >=30GiB free disk; check before starting a worker and before saves.
  Queue prevents idle sleep while running without changing Windows power policy.

## Data and protected splits

Clone guarded native train/dev into data/processed/full_data_benchmark_v1.
Expected 16,913 train / 2,120 dev; train counts 10,326 / 3,331 / 3,256.
Raw source datasets, historical tensors, labels and code are not changed.
PhoBERT keeps historical segmented input tensors; XLM-R tokenizes raw text using
its own pinned tokenizer. Both max_length=256; report truncation/coverage instead
of assuming equal token counts imply equal information.

Require identical row IDs/golds and no cross-split connected groups. For the NEW
tokenizer only, a predeclared protected-test TEXT-ONLY hygiene pass computes input
hashes, never labels, predictions, metrics, examples or selection decisions. The
test source is not transformed or changed; record this access explicitly. Any
train/dev or train/test token collision BLOCKS the suite without silently removing
rows. Previous raw/near-duplicate guards remain applicable; no claim of perfect
deduplication or unknown pretrained-corpus contamination exclusion.

## Gates and analysis

Before full training, all arms must pass: finite loss/backward, schema/mask tests,
three CPU objective tests including group equivalence, repeat in a fresh process,
interrupted optimizer-boundary resume equivalence, saved predictions/metrics,
and resource feasibility. Smoke uses 32 train / 12 dev solely for plumbing, not
model ranking. A smoke-only weighted-loss epoch checks DRW mechanics as well.
Freeze code/config/environment/data/model hashes before smoke; changes require
a new lock and repeated gates, never rewriting completed full-run identities.

Report mean/sample SD, paired deltas, per-class F1/recall, CLEAN FPR, calibration,
runtime/VRAM/parameters. Backbone comparison includes pretraining, tokenization,
capacity and stochastic microbatch differences; NOT a pure architecture effect.
A fixed recipe is not evidence of each backbone's optimally tuned performance.
Practical signal: >=.005 mean MF1, >=2/3 paired wins, mean OFF/HATE recall drops
<=.01 and CLEAN FPR rise <=.005. These are project screens, not significance.
No automatic new architecture/ViHSD/transfer queue follows this benchmark.

Dev has been repeatedly inspected; disclose adaptive reuse. ViCorp test remains
unscored. Historical ViHSD test exposure is not erased by new seeds or guards.

## Operations

Use tools/run_full_data_benchmark.py prepare, smoke, launch, status, pause, resume.
Pause marker is checked at each optimizer boundary; wait for paused before shutdown.
Rolling checkpoint includes optimizer, scheduler, scaler, RNG, position and best
epoch. Unexpected shutdown may redo work since the last 100-update checkpoint.
All setup/testing/queue artifacts stay in this project. No Drive/publisher upload.
