# Native Classification Baselines V1

Authorized 18 October 2026 before baseline outcomes. Six full runs: PhoBERT and
ViSoBERT, paired seeds42/2024/3407. Separate baseline budget, not stage-C candidate
budget. Smoke and failed/resumed worker time are charged to a30-hour worker limit.
No automatic retry, seed extension, tuning, candidate or additional corpus queue.

## Questions And Contrasts

PhoBERT masked-mean plus linear versus frozen native M0 measures the benefit of
the more complex head under the same sentence labels and training recipe.
ViSoBERT with the same simple head provides a second encoder/tokenizer baseline.
MS10 and MS1 are contextual comparisons with additional span supervision.
Neither baseline is an exact reproduction of a published task recipe. Different
graphs consume RNG differently; equal seeds do not imply identical trajectories.
Changing backbone also changes tokenizer, representation and pretraining exposure.

## Fixed Architecture And Training

Pretrained encoder -> attention-mask mean of nonpadding states (including BOS/EOS)
-> dropout0.2 -> one linear layer with three logits. No auxiliary heads/losses.
Original pinned pretrained weights, no fine-tuned HSD checkpoints. Mean pooling
is fixed in advance, not chosen against CLS/max after observing development.

Both use the existing project main CE + symmetric R-Drop(alpha1), CB-DRW beta0.9999
from epoch4, AdamW encoderLR2e-5/headLR5e-4, weight decay0.01, warmup0.1, linear
schedule, max_length256, batch2/accum8, eval batch4, five epochs, BF16 and gradient
checkpointing. Same train sampler, earliest strictly best dev Macro-F1 selection.
Save every100 optimizer updates and epoch boundary with optimizer/scheduler/RNG.
All five epoch scores are retained. Fixed budget is not a claim of optimal tuning
or identical convergence. Any training issue requires a recorded protocol change.

## Data And Tokenizer Guards

Read the frozen native views:16913 train/2120 dev, same row IDs/order, labels and
group guards. Raw inputs are preserved. PhoBERT uses the existing segmented
model_text and must reproduce cached PhoBERT token IDs/masks exactly. ViSoBERT
uses raw text with its pinned tokenizer, without externally applied segmentation.
Create separate classification-only tensor caches; missing targets/spans are not
invented or used. Character span alignment is unnecessary for these baselines.

Audit train/dev full token lengths, truncated examples, mean retained-token ratio,
unknown-token frequency, and exact model-input collisions at256. Fail before
training if a train input equals a dev or protected-test input. Identical dev
inputs remain in official dev and are reported. Same256 tokens need not cover
the same amount of text across encoders.

For the tokenizer-specific protected-test collision check ONLY, stream the review
column of the hashed original test snapshot; never access category/toxic_spans,
run a model, select settings, or export test records/tensors. Store only hashes
and aggregate overlap counts. Test texts were previously used for hygiene;
this expands that disclosed hygiene check to model-input identity. Training and
evaluation remain strictly train/dev; test scores stay locked. Original receipt
paths under OJT are missing; use the exact recorded immutable raw snapshots whose
SHA-256 matches the receipt, as documented in protocol08.

## Execution And Reporting

Before full runs: frozen source/weight/environment/config/cache hashes; CUDA and
disk/RAM check; unit tests; one real-model24-train/12-dev smoke per arm, seed42,
one epoch. Verify finite losses, finite3-class probabilities, save/reload metrics,
optimizer/RNG checkpoint, encoder capacity, and actual VRAM. Both smokes must pass.
Run seed42 PhoBERT then ViSoBERT, then seed2024 both, then seed3407 both. Queue
blocks duplicates, prevents automatic sleep, and resumes the same checkpoint.
STOP_REQUESTED in output requests termination of the worker process tree; recovery
uses the last atomic checkpoint. Conservatively charge interrupted active time.

Report mean/sample SD and per-seed Macro-F1/accuracy/per-class precision/recall/F1,
confusion matrices, CLEAN false alarms, OFF/HATE misses, all epochs, parameter
counts, time and peak VRAM. Recompute metrics from exported dev predictions.
Three-seed dev comparisons are exploratory, selected on this same dev set.
Never select the best seed as the mean, or combine partial unmatched means.
Discuss differences from M0/MS and tokenizer coverage before choosing a candidate.
Model access is research-only for ViSoBERT; keep private dataset artifacts private.

Primary model source: https://huggingface.co/uitnlp/visobert
Paper: https://aclanthology.org/2023.emnlp-main.315/
No new architecture superiority, faithfulness, or journal novelty claim is made.
