# Native Class-Boundary Contrastive Benchmark V1

Date: 2026-10-24. User authorized implementation after research note29.
Status at declaration: no new model outcomes. Nine full runs maximum, first half
of existing C ceiling18, not nine extra runs outside that budget. Max48 worker
hours includes smoke, recovery, failures and resumes. No automatic further stage.

## Question And Scope

Does LAHN-style hard-negative selection improve over both the matched main-loss
control and random-negative contrastive learning on native ViCorpReviews dev?
This is a controlled adaptation of an existing mechanism, not a novelty claim or
exact reproduction of LAHN. Human semantic review/native definition clarification
is pending. We may benchmark unchanged supplied native labels, but cannot claim
that ambiguous cases were adjudicated, gold is wrong, or the model understands
the intended ontology. Do not edit, relabel, filter away or regenerate native gold.
Publication/semantic conclusions still require the planned review.

## Source Audit

Primary paper: https://aclanthology.org/2024.findings-acl.957.pdf (sections3/4.2).
Official repository: https://github.com/Hanyang-HCC-Lab/LAHN
Revision: ea2f92fd7015be8c6dd9f7ebf2c786ba39d073d5.
Downloaded README/license/model/train/loss/config files remain untouched in
`reference/literature/20261024_lahn`; preflight records their hashes. Reference
code is not executed and its dependencies are not installed in the active env.

Important differences: upstream `Ours` uses BCEWithLogitsLoss, whereas the paper
describes InfoNCE and algorithm1 CE on the positive/negative logits. Upstream also
contains binary-only label logic, CLS/pooler representations, a hyperparameter
grid and test evaluation each epoch. We do NOT copy these into the native runner.
Our loss is explicit InfoNCE including the positive in the denominator. R1/R2
use the SAME loss; the tested contrast is the selection of negatives, not which
interpretation of upstream loss wins. Report these differences in any paper.

## Fixed Configuration

Native immutable16913 train/2120 dev, pinned PhoBERT-base revision from prior
runs. Max length256, batch2, accumulation8, eval4, epochs5, BF16, gradient
checkpointing; original encoder/head LR2e-5/5e-4, dropout.2, weight decay.01,
warmup.1, R-Drop1, CB beta.9999/DRW epoch4. No span or target losses.
New model initializes from ORIGINAL pretrained PhoBERT, not selected dev-trained
LS checkpoints. Mean pooling includes non-padding BOS/EOS, as prior simple heads.

R0/R1/R2 identical encoder/classifier graph and initialized tensors per seed,
same train order, full example exposure and optimizer updates. All compute two
online dropout views, deterministic eval-mode EMA positive, queue and contrast
diagnostics; R0 contrastive coefficient0, R1/R2 coefficient0.1.
0.1 is a conservative fixed adaptation choice, NOT the original LAHN mixture.
No search or outcome-dependent replacement. Results constrain this recipe only.

Queue512, warmup128 entries, up to16 negatives, temperature.07, EMA momentum.999
once per optimizer update. These queue/temperature/momentum settings lie in the
published search choices; choose once, do not search. Teacher initialized as an
exact copy, gradients disabled, dropout off. Queue stores detached raw pooled
features; cosine similarities use normalized features. Current EMA classifier
on queued raw features supplies the probability weight without classifier
dropout. Unlike upstream normalized-CLS classifier weighting, this matches the
representation consumed by our trained main classifier; disclose adaptation.

R1 samples uniformly without replacement from eligible queue entries using a
dedicated checkpointed CPU RNG. R2 ranks by cosine(anchor,key) times
P_EMA(anchor_gold_class | queued_raw_feature). Stable index tie-break.
Each online view gets positive from the same sentence through EMA; average the
two InfoNCE losses. Positive and selected negatives all enter logsumexp denominator.
Queue updated AFTER backward on each microbatch. Teacher EMA updates AFTER each
optimizer update. Queue persists across epochs and checkpointed resumes.

Eligibility: different native class and different connected duplicate/model-input
group. TRAIN groups with conflicting native labels are excluded from contrastive
anchor/negative roles, retained unchanged for the main objective in ALL arms;
report count, do not call them confirmed annotation errors. If fewer16 eligible
entries, use all; no candidates or warmup means differentiable zero contrast.
No development error IDs, labels, text, gold spans or review tags enter mining.
Model-input collisions across train/dev cause a hard stop, not silent deletion.

## Verification And Recovery

Preflight verifies prior provenance, pinned encoder cache, native tensor/data
hashes, no cross-split group/input collision, train-only lineage, package versions,
GPU>=5GiB free/disk>=35GiB/RAM>=3GiB. No test reader.
Unit tests: exclusion, out-of-range IDs, label mismatch, singleton/empty candidates,
FIFO/detachment, dedicated RNG, EMA and queue restoration, group conflicts.

Real smoke each arm:160 train/24 dev,1epoch (10updates) using actual512 queue so
contrast activates after128 train observations. R1/R2 recovery probes each stop
after update9, when contrastive loss is active, then resume. Require bitwise
online/EMA/queue equality, identical sampler state and prediction files against
uninterrupted smoke. Check all three initialized graphs and tensor hashes match.

Full order: seed42 R0/R1/R2, seed2024 R0/R1/R2, seed3407 R0/R1/R2. Each full run
5290 optimizer updates. Select earliest best epoch by native-dev Macro-F1 only.
Save progress every10updates, atomic checkpoint every100updates and each epoch;
STOP_REQUESTED saves at next optimizer boundary (up to8 microbatches).
Checkpoint contains optimizer/scheduler/scaler, online/teacher/queue, global and
sampler RNG, batch position/history/counters. Epoch-specific selected checkpoints
avoid a partial later epoch overwriting the checkpoint referenced by resume state.

Manual power-off without waiting for checkpointed pause can lose work since the
last save. Supervisor prevents automatic sleep while active, restores on exit.
Failure ends queue; no automatic retry or hyperparameter change. Resume validates
hashes and skips only completed runs whose metrics/predictions are reverified.

## Predeclared Screen

R2 must exceed BOTH R0 and R1 by mean Macro-F1>=0.005 with>=2/3 paired wins.
Against R0: CLEAN<->OFFENSIVE cross-confusions on ALL dev reduced>=10%; CLEAN
false-positive rate increase<=0.005; OFFENSIVE and HATE recall drops<=0.01.
Report sampleSD, all classprecision/recall/F1, paired gains and harms. No conclusions
from partial seeds. Statistical intervals follow only after all nine complete;
this screen is not a significance claim. Failure closes this bounded recipe;
success requests analysis and separately authorized confirmation, not auto-training.

Human panel129/60 cases is exploratory, not an independent confirmation set.
Dev has been reused: disclose selection bias. No final test or behavioral
challenge evaluation until method and evaluation protocol are locked.

## Commands

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe tools/run_boundary_contrast.py --preflight
.\.venv\Scripts\python.exe tools/run_boundary_contrast.py --smoke
powershell -NoProfile -ExecutionPolicy Bypass -File tools/start_boundary_contrast.ps1
.\.venv\Scripts\python.exe tools/boundary_contrast_status.py
```

To pause, create `experiments/boundary_contrast_v1/STOP_REQUESTED`, wait for paused
state and no worker. Remove it only after explicit resume request, then launcher.
