# Protocol 17: One Fixed Ensemble-Distillation Feasibility Test

Frozen before new training, 2026-11-08, Asia/Bangkok. User authorized proceeding
after reviewing note44. This is conventional output-KD feasibility, NOT a novel
architecture or journal-ready method. Only this queue is authorized here.

## Question And Prior Evidence

Can one PhoBERT masked-mean/linear classifier retain complementary information
from the paired PhoBERT/XLM-R-large teachers? The post-hoc DEV probability average
was .787515 versus matched linear .782192. That motivated this experiment; it is
not an independent target, a promised gain or an optimal teacher. Reused DEV and
DEV-selected teachers make this exploratory. No claim of a fresh holdout.

Nearest-method reading on 08Nov: Hinton2015, full section2 (soft targets, same
temperature, T-squared scaling and hard-label combination), and ToXCL2024,
sections2.2/3.2.3 (classifier KD for toxicity within a detection/explanation model).
Our two fixed classification teachers and native three-class student are a
feasibility setting, NOT an asserted advance over those methods. No novelty
clearance or replication of ToXCL is claimed. Implementation cross-checked with
the official PyTorch KD tutorial. Sources:

- https://arxiv.org/html/1503.02531v1
- https://aclanthology.org/2024.naacl-long.359.pdf
- https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html

## Data And Teachers

Clone protocol16's guarded eligible train/dev tensors for BOTH tokenizers into
data/processed/distillation_v1; no raw data, preprocessing or native gold changes.
16,913 train (10,326C/3,331O/3,256H), 2,120 dev (1,307C/405O/408H).
Preserve exact order, row/group IDs, native labels and overlap exclusions.
No new test-text access, no test labels, inference or scoring. Protocol16's
previous TEXT-only test hashing remains disclosed, not repeated or erased.

For each seed42/2024/3407, teachers are that SAME seed's protocol16 earliest-best
PhoBERT-linear and XLM-R-large checkpoints. Both were fitted on eligible train
and selected on dev. Cache their logits on TRAIN ONLY in eval/no-grad mode,
using segmented PhoBERT and raw-text XLM-R tensors from their respective clones.
Record checkpoint/data/code/runtime hashes. Do not route by gold, confidence,
length, manually reviewed cases or per-case performance. No new teacher fits.
Teacher fitting includes these train labels; ordinary in-sample distillation,
NOT out-of-fold targets or evidence of a fresh train-internal validation set.

Cache FP32 logits (teacher forward bf16 as in protocol16 eval), then compute:

    q1 = .5*softmax(z_phobert) + .5*softmax(z_xlmr)
    log_qT = log_softmax(log(q1)/2)
    L_KD = (T*T)/(2*N_group) * sum_j KL(qT || softmax(z_student_j/T))
    L = L_protocol16_CB_DRW_RDrop + .5*L_KD

Teacher log probabilities use stable logaddexp, not clipped probabilities.
The arithmetic mean is formed at T=1 FIRST; then the resulting distribution is
softened. This is explicitly NOT mean(softmax(z_teacher/T)). No fitted teacher
weight/temperature, calibration, hidden-state alignment or confidence selector.
KD is uniform across samples/classes, detached, present in all5epochs. The
original supervised CE and R-Drop coefficients are not reduced. It is an
additive conventional KD baseline, not claimed to reproduce another paper's
whole training recipe.

## Student And Matched Reference

One architecture/configuration, full train, seeds42/2024/3407, five epochs.
Student starts from ORIGINAL pretrained PhoBERT-base and fresh mean-linear head,
not the finished teacher. Inference uses ONE encoder, argmax at T=1.
Reuse protocol16 PhoBERT-linear ONLY after verifying original code/config/env,
data tensors, runtime, initialization, sample order and optimizer/schedule.
All substantive non-KD settings identical: microbatch2/accumulation8, effective16,
encoderLR2e-5/headLR5e-4, wd.01, AdamW foreachFalse, warmup.1, linear schedule,
dropout.2, R-Drop1, beta.9999, DRWstart4, eager, strict deterministic, bf16,
gradient checkpointing. CE uses group weight sum; KL uses group sample count.
Earliest maximum dev MF1 selects checkpoint; keep all5epoch metrics.

GPU smoke: real train-only teacher caches on32train rows; student32train/12dev,
one epoch. Check fresh-repeat AND optimizer-boundary interrupted/resumed KD
states/predictions exactly, plus zero-KD replay EXACTLY against protocol16's
already completed linear smoke (including optimizer/scheduler/scaler/RNG).
An alpha-zero objective returns the baseline directly. Verify all three full
student initial model/RNG/order fingerprints against their old paired reference.
If any pairing fails, STOP; do not add replacement baseline fits silently.

## Scope, Resources And Stopping

Exactly3 new full supervised fits. At most18 cumulative WORKER hours including
all teacher caches, smoke, retries and interrupted attempts; six-hour per-attempt
ceiling, one-hour total smoke ceiling, >=30GiB free disk, >=10GiB free CUDA before
worker launch, >=3GiB RAM. Sequential GPU workers, no simultaneous hypotheses.
CPU preparation/tests/hash reading are not GPU workers. A throughput-based
projection is checked after the first full seed's caches; if remaining work is
not feasible within the cap, stop rather than extend budget automatically.
No automatic retries after an error; explicit resume checks locks and ledger.
Pause at optimizer/cache-batch boundaries; atomically save exact RNG/optimizer/
scheduler/scaler/epoch/order position. Hard shutdown may replay since last save;
clean pause recommended. Ledger conservatively charges interrupted attempts.
Do not delete historical models/caches or alter global environments for space.

Primary practical screen over all3 paired seeds:

- Mean dev MF1 gain >=.005 and positive gain in >=2/3 seeds.
- Mean OFF and HATE recall changes each >=-.01.
- Mean CLEAN FPR increase <=.005.

All must pass; this is NOT a statistical significance claim. Report individual
seeds/mean/sampleSD/per-class confusion/calibration/training cost even if failed.
Do not drop seed3407 or select best run as the primary comparison. Teacher
ensemble remains contextual, not a new student fit. No test evaluation now.

Failure closes THIS fixed feasibility recipe, not every possible KD algorithm or
the dataset's performance ceiling. No auto alpha/T/teacher/gating/loss/epoch
sweeps. A passing result requires further mechanism/nearest-method work and a
separately frozen confirmation/evaluation plan before a journal method claim.
