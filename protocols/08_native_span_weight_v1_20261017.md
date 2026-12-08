# Native ViCorpReviews Span Positive Weight Intervention V1

Authorized on 17 October 2026, before any new training outcome. This is stage B
of research plan 23: one arm, three fresh training runs, seeds 42/2024/3407.
Do not automatically launch a second intervention or another architecture.

## Question And Falsifiable Prediction

Does changing span CE positive-class weight from the train-derived cap10 to
cap1 reduce overprediction on native ViCorpReviews, and what happens to
classification and minority-class recall? Keep span loss coefficient 0.1.

Expect higher mean positive-example character precision, lower empty-gold
false-positive rate, and lower predicted/gold character count ratio. Report
character recall, positive-only character F1, and any-positive detection recall
alongside these: precision obtained by predicting no evidence is not success.
No guaranteed gain is assumed. The completed gradient diagnostic did not show
span-gradient domination and sometimes showed worse alignment at weight1.
Weighted CE normalizes by the sum of class weights, so this intervention does
not simply divide the auxiliary gradient magnitude by ten.

Primary causal contrast: MS weight1 minus frozen MS weight10, paired by seed.
M0 is a secondary classification reference, not a trained span baseline. Reuse
the completed native reference runs only after config/code/data/environment,
initialization, parameter count, and prediction/checkpoint identity checks.

## Fixed Training And Data

Reuse the unmodified native trainer, JournalPAC multitask graph, losses, RNG
schedule and sampler. Initialize from pinned original PhoBERT, never a trained
reference checkpoint. Only the span positive-weight cap changes; administrative
experiment/output names also change. The inherited protocol_id identifies the
frozen native data-loader contract; this experiment has a separate ID and lock.

Data remain the previously cloned, guarded native views: 16,913 train, 2,120 dev.
No further transformation or copying is needed. Read-only views and tensors,
their original-source hashes, and prior source locks are reverified. Target
loss stays zero and labels absent. Unknown spans stay masked. No test examples,
labels or inference are loaded; original raw test files may only be SHA-checked
through the existing hygiene lock, with historical text-only overlap audit
disclosed in protocol 06. No raw text is exported into public artifacts.

Preflight found the three original receipt paths under D:/CODEFPT/OJT/LLM absent.
The 11 October receipt records identical immutable raw snapshots under this
workspace, and their three SHA-256 values still match the historical lock.
Use those exact recorded snapshots for byte checks, recording missing original
paths explicitly in the new lock. Do not rewrite old locks, silently substitute
unrecorded data, or claim the now-unavailable originals were freshly verified.

Five epochs; batch2/accumulation8; max_length256; eval batch4; BF16; gradient
checkpointing; encoder LR2e-5, head LR5e-4; warmup0.1; dropout0.2; R-Drop1.0;
CB-DRW beta0.9999 from epoch4. All other resolved MS values are inherited exactly.
Select by dev Macro-F1, earliest strict maximum; record all five epoch results.
No threshold search, augmentation, extra epochs, seed dropping, or test tuning.

## Execution, Recovery And Budget

Preflight verifies frozen inputs and all six completed full reference runs,
and the original MS smoke reference. Minimum resources inherit the native
config: GPU4 GiB free, disk30 GiB free; also require host RAM3 GiB free.
Core package versions must match the reference lock.

Run a real PhoBERT smoke on the same fixed 24 train/12 dev subset for one epoch,
seed42. Verify cap1 is actually applied, targets absent, initialization matches
the historical MS smoke, optimizer/RNG checkpoint complete, and both prediction
exports reproduce metrics. Smoke scores never count as evidence.
The reference smoke's train-derived positive weight is below its cap10; validate
that exact subset-derived value rather than assuming the smoke weight equals10.

Then run only MS weight1 at seeds42,2024,3407 sequentially. Three full-run slots
are committed from the stage-B maximum of six; the other three are not queued.
Maximum worker wall time including smoke, restarts and failed attempts: 12 hours.
Historical full MS runs took about 1.8-2.3 hours each; estimate 6-7 hours total,
subject to hardware load. No automatic retry after a child failure.

The queue records child PID, progress, run ledger and cumulative runtime, prevents
Windows automatic sleep while active, and restores normal sleep behavior on exit.
It resumes the same run from optimizer/scheduler/scaler/RNG checkpoints every100
updates and at epoch boundaries. Resume is the same seed/config, not a new
independent run. Charge interrupted launches conservatively against wall budget.
Repeated completed runs are validated and skipped. A STOP_REQUESTED file in the
new output directory stops the active worker using its last saved checkpoint.
No historical files are overwritten. Duplicate active training queues are blocked.

## Reporting And Decisions

Report all seed-level results and mean/sample SD: Macro-F1, accuracy, per-class
precision/recall/F1, confusion matrices, CLEAN-to-harmful FPR, OFF/HATE-to-CLEAN,
and supported raw-character span metrics. Positive-example precision/recall and
predicted/gold length ratios are averages of per-example values, not pooled
counts. Zero predicted characters have precision0. Retain coverage/missingness.
Use the same dev span-support rows; do not remove errors or relabel examples.

Show paired deltas versus MS10 and M0 using only completed matched seed sets.
Partial summaries are provisional; no decision until all three runs complete.
For each comparison, report the prospective classification screen from plan23:
mean Macro-F1 gain >=0.005, >=2/3 paired wins, mean OFF and HATE recall losses
no worse than0.01 each, CLEAN FPR increase <=0.005. This is a screening heuristic,
not a significance test. MS10 is the primary contrast; M0 is secondary context.

An improved extraction trade-off without classification gain resolves a useful
question but is not a better classifier. If improved precision comes with lost
span detection/recall, report that limitation; do not promote solely on FPR.
Results remain dev-selected and exploratory, not final-test evidence or journal
novelty. Do not extrapolate to ViHSD, human semantic causes, or faithfulness.
After completion, interpret the recorded outcomes and choose/close one branch
within the existing plan; do not tune a new arm based on a partial mean.
