# Train-Only TAPT V1

Declared 28 October 2026 before new training outcomes. User authorized this test
after the proposed TAPT comparison. This consumes the remaining nine stage-C
job slots: three MLM adaptation jobs and six supervised jobs, not nine additional
classifier trials. Ceiling 48 worker-hours includes smoke, recovery, failures,
and resumes. No automatic extension, tuning grid, other corpus, or final test.

## Question

Does fixed train-only task-adaptive masked-language pretraining improve the same
PhoBERT mean-pooling classifier on unchanged native ViCorpReviews labels?
This is a pipeline efficacy comparison with EXTRA pretraining compute, not a
parameter/compute-matched architecture claim or a novel TAPT method.

Method source: https://aclanthology.org/2020.acl-main.740/
Implementation reference: installed Transformers AutoModelForMaskedLM; official
MLM guide https://huggingface.co/docs/transformers/en/tasks/masked_language_modeling
This is an adaptation, not an exact reproduction of that paper's recipe.

## Data And Isolation

Reuse the frozen guarded 16,913 TRAIN / 2,120 DEV examples and segmented PhoBERT
inputs, max length 256. Preparation clones the selected tensors into
`data/processed/tapt_v1` with checksums and row/group IDs. No edits to old caches,
raw data, preprocessing, supplied labels, review files, or old model weights.
Original train/dev component and exact model-input guards must pass again.
The historical protected-test duplicate guard receipt is preserved; do not reopen
test text/labels/tensors or run test inference during this experiment.

MLM reads a separate TRAIN-only tensor containing just input_ids/attention_mask;
no class, target, span, review, DEV or TEST tensors. No test/dev transductive
pretraining. Classifier uses unchanged native labels. The reviewed 60 DEV cases
and adjudication labels never enter training. Semantic guideline uncertainty
limits claims; it does not authorize replacing gold or blocking native scoring.

## Fixed Recipe

- Original `vinai/phobert-base` revision
  `c1e37c5c86f918761049cef6fa216b4779d0d01d`, local cache only. Checkpoint contains
  a pretrained MLM head; reject missing pretrained weights, do not initialize a
  fresh language-model head silently.
- For EACH seed 42/2024/3407 start MLM from original weights, three epochs,
  learning rate 1e-5, AdamW weight decay .01, linear decay, 10% warmup,
  batch 2 / accumulation 8, BF16, non-reentrant gradient checkpointing, clip 1.
- Dynamic subword masking: eligible non-special text tokens have probability .15;
  ensure at least one selected token per nonempty example. Selected tokens use
  80% MASK / 10% random non-special token / 10% unchanged. Stateless per-row,
  per-epoch, per-seed masks permit exact recovery. No word-order augmentation.
  Equal microbatch mean MLM losses within an accumulation group; report token
  counts and losses as diagnostics, not downstream success measures.
- No MLM validation-based model selection: export the FINAL epoch-3 encoder.
  Three epochs is a fixed bounded choice, not proven optimal. MLM updates 3,174
  per seed; pretraining loss reduction is not sufficient to claim improvement.
- For each seed, newly instantiate the SAME original `LinearBaseline`, seed and
  head; load adapted encoder only in TAPT arm. The unused original pooler may
  remain unchanged if absent from the MLM encoder. Reset initialization RNG
  before each classifier so head state, dropout RNG and sample order are paired.
- Both classifier arms retain all historical recipe settings: mean pooling over
  non-padding states including BOS/EOS, dropout .2, original LRs 2e-5/5e-4,
  effective batch16, five epochs, R-Drop1, CB beta .9999 starting epoch4.
  No span or target losses, no hierarchy, thresholds, or extra tuning.
- 5,290 supervised updates per run, earliest best DEV Macro-F1 epoch selected.
  Fresh control reruns are primary; prior ~.782/.784 results are context only.

Order: per seed, MLM -> original control -> adapted classifier. Nine full jobs
total. Report 3 MLM and 6 classifier jobs separately, total pipeline time and
GPU memory, paired deltas, means/sample SD and all per-class metrics.

## Preflight, Smoke And Recovery

Check resource availability, local pinned model/tokenizer hashes, frozen
dependencies and historical input checksums. Full classifier train/dev tensors
must match cloned source tensors exactly; MLM copy must contain no labels and
have identical TRAIN input IDs. No input hashes may cross TRAIN/DEV.

Tests cover masking, special/padding exclusion, at-least-one selected token,
row/batch/resume stability, label rejection and encoder transfer. Real CUDA smoke
uses32 TRAIN/16 DEV, one epoch, two optimizer updates for MLM and each classifier.
Also stop after update1 and resume each stage; compare final model, optimizer,
scheduler/RNG and predictions to uninterrupted smoke. Full runs use original
pretrained weights, NOT smoke-trained encoders.

Checkpoint at every100 updates and epoch boundaries, plus a cooperative stop at
the next optimizer boundary. Save model/optimizer/scheduler/scaler/global RNG,
epoch and next-batch position, loss/history and identity hashes. Keep epoch-named
selected states so interruption cannot silently change checkpoint selection.
Pause marker: `experiments/tapt_v1/STOP_REQUESTED`. No automatic retry after
failure, no deletion of a pause marker without explicit resume.

## Screen And Stopping

After all paired seeds complete, adapted minus control mean DEV Macro-F1 must
be >=.005 with >=2/3 seed wins, mean OFFENSIVE/HATE recall drops <=.01 and mean
CLEAN FPR increase <=.005. All guards are checked; do not switch to accuracy as
primary. This is the existing pragmatic screen, NOT significance or journal
acceptance evidence. Partial-seed summaries are status only, not a decision.

Failure closes this fixed TAPT recipe, not all adaptation research or a claim
that the dataset has reached a ceiling. Success permits analysis/confirmation
planning, not auto-opening test or promoting the model into a journal claim.
Dev has already been inspected repeatedly; disclose selection bias. Post-review
consensus is not a new independent annotation-agreement experiment.

## Commands

```powershell
.\.venv\Scripts\python.exe -m tools.run_tapt_v1 --prepare
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m tools.run_tapt_v1 --smoke
.\.venv\Scripts\python.exe -m tools.run_tapt_v1 --launch
.\.venv\Scripts\python.exe -m tools.run_tapt_v1 --status
.\.venv\Scripts\python.exe -m tools.run_tapt_v1 --pause
.\.venv\Scripts\python.exe -m tools.run_tapt_v1 --resume
```

Launchers use only the isolated interpreter and hidden subprocesses. No global
package/PATH/driver changes. The supervisor prevents system sleep while active,
but cannot prevent user shutdown; wait for checkpointed pause before shutdown.
