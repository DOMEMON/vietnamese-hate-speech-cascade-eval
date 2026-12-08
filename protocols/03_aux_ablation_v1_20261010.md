# Target/Span Supervision Ablation V1

Locked before long training on 10 October 2026, following user authorization
to run overnight. This is a development experiment, not a journal result yet.

## Question And Controls

Does auxiliary target/span supervision improve the primary three-class task
beyond the multitask graph's representation and dropout behavior?

| Arm | Target loss | Span loss | Graph |
|---|---:|---:|---|
| M0 | 0 | 0 | Existing multitask |
| MT | 0.2 | 0 | Existing multitask |
| MS | 0 | 0.1 | Existing multitask |
| MTS | 0.2 | 0.1 | Existing multitask |

All heads and queries remain present in all four arms. The frozen loss still
computes both auxiliary terms and multiplies them by the declared weights;
there is no conditional forward branch or changed RNG consumption. Zero-weight
heads may undergo optimizer weight decay, but do not receive auxiliary-label
gradients. M0 is NOT the `pac` variant. The older PAC results remain contextual
baselines, not a parameter/dropout-matched supervision control.

## Frozen Training

- Seeds: 42, 2024, 3407; run M0's three seeds first, then MT, then MS.
- Reuse the frozen `pilot_v1` train/dev views, including availability masks.
  No repartitioning, relabeling, augmentation or new preprocessing.
- 17,283 training rows; 2,390 primary development rows; auxiliary development
  views are the previously audited 924 target and 838 span rows.
- PhoBERT revision, tokenizer, architecture, initialization, batch order,
  CB-DRW/R-Drop, five epochs, learning rates, LR schedule, effective batch size,
  mixed precision and checkpoint selection remain in `full_dev_v1.json`.
- Primary selection: highest primary development Macro-F1 within five epochs.
  No test loading or test-based selection. Exact/normalized/audited near-duplicate
  groups remain excluded across training and development tasks.
- Do not modify `src/train_full.py`, `src/train.py`, `src/model.py`,
  `src/alignment.py`, the historical config, old outputs or raw datasets.
  New orchestration resolves separate arm configs and invokes the same trainer.

## Reference Reuse And Safety

MTS uses the three completed `full_dev_v1/multitask_seed*` runs only after
checking training-affecting config fields, code hashes, environment versions,
parameter counts, update counts, dataset fingerprints and prediction hashes.
Metadata/result/prediction/best-checkpoint hashes are then locked by this suite.
If equivalence cannot be demonstrated, stop this protocol; create a new
protocol rerunning all four arms instead of silently mixing incompatible runs.

Run unit tests, preflight source/cache/resource checks and four PhoBERT smoke
runs before the full queue. Smoke runs use the trainer's existing 24/12/12-row
limits and one epoch, and cannot be counted as development experiments.

The queue is sequential. Checkpoints store optimizer, scheduler, scaler,
epoch/batch offset and Python/NumPy/Torch/CUDA RNG. A restart skips verified
complete runs and resumes incomplete runs at the latest saved update. With
100-update checkpoint spacing, an interruption may require replaying work since
the last checkpoint. A Windows execution-state request prevents automatic system
sleep while the queue runs; display sleep remains allowed. This cannot prevent
a manual shutdown, power failure or forced operating-system restart.

## Analysis And Decision

Report all three seeds, means and sample SD for primary Macro-F1/accuracy and
each class's precision, recall and F1. Also report OFF-to-CLEAN, HATE-to-CLEAN
and CLEAN-to-harmful counts. Paired deltas compare MT/M0, MS/M0, MTS/M0,
MTS/MT and MTS/MS on the same seed. Report the exploratory interaction
`MTS - MT - MS + M0`; do not infer significance from three seeds.

If MTS improves over PAC but not M0, do not attribute the old gain to auxiliary
annotations. If MT/MS exceeds MTS, investigate negative transfer before adding
architecture. If gains survive M0, next consider annotation-content/coverage
controls. Full conclusions wait for all seeds, not the first favorable run.

The existing target four-state and aligned-subword span metrics remain labeled
diagnostics. Native target and raw-character span metrics require a separate,
versioned posthoc evaluator aligned with author definitions; do not rename these
old diagnostics as native scores. Error-review sheets may sample development
errors, but human labels must remain blank until independently reviewed.

ViCorpReviews is pending authorization and is not accessed in this queue.
ViTHSD/ViHOS share source material with ViHSD; this is not evidence of
independent-domain generalization. Dev has already informed research choices.

## Operations

From `D:\CODEFPT\NLP_journal`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\run_aux_ablation.py --preflight
.\.venv\Scripts\python.exe tools\run_aux_ablation.py --smoke
powershell -NoProfile -ExecutionPolicy Bypass -File tools\start_aux_ablation.ps1
.\.venv\Scripts\python.exe tools\aux_ablation_status.py
```

The same launcher resumes after an interruption. Do not run two training
queues simultaneously. Results are written only to the new suite directories.
