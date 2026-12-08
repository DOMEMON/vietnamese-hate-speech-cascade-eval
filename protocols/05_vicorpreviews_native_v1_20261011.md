# ViCorpReviews Native V1 Preparation

Date: 2026-10-11. User has authorized the next planned experiments. This
implementation prepares data and runs CPU diagnostics only; it neither starts
training nor edits the concurrent journal experiment suite.

## Ownership And Scope

New implementation: `tools/prepare_vicorpreviews_v1.py`.
New tests: `tests/test_vicorpreviews_preparation.py`.
New outputs only: `data/processed/vicorpreviews_v1/` and
`audits/vicorpreviews_preparation_v1/`. Existing output directories are refused.
No README, shared configuration, training code, cache, receipt audit, or source
dataset is changed. Private data and derived records remain local. Do not
redistribute data; access remains subject to the received agreement.

## Native Supervision

Use the supplied HSD category strings exactly: CLEAN=0, OFFENSIVE=1, HATE=2.
These are local native class IDs, not an asserted mapping to the ViHSD ontology.
Unrecognized train/dev labels fail preparation. No test labels or annotations
are consumed. No ABSA aspects or ViTHSD-style targets were supplied.
`target_labels` remains `[-100, -100, -100, -100, -100]` for compatibility with
the existing tensor interface only. Never infer targets from company metadata.

Each derived row keeps the exact raw review, exact original toxic_spans field,
native category, source split and zero-based CSV row index, and text hashes.
Reviewer/company metadata does not enter model inputs or derived records.
`model_text` is exactly existing `pyvi.ViTokenizer.tokenize(raw)` output.
Placeholders are never substituted, deleted, or reverse-mapped to real names.
Raw `[PERSON]` / `[COMPANY]` remain literal; PyVi may space their brackets in
model_text. NFC and other PyVi transformations are retained and audited, never
silently used to repair raw annotations.

## Phrase-To-Offset Adapter

Reuse `tools.audit_vicorpreviews.span_diagnostic` on raw text. Accept a JSON list
of nonblank strings only when every phrase occurs exactly once and there are
no duplicate entries. Overlapping uniquely located phrases form a union of raw
Python character indices; intervals are half-open. These are derived offsets,
not author-provided offsets. No normalization, accent stripping, case folding,
fuzzy search, metadata substitution, or first-occurrence guess repairs spans.

An explicit `[]` is observed empty supervision. A blank/missing field is missing,
never an empty negative annotation. Any invalid, unmatched, multiply occurring,
or duplicate phrase makes the entire row's span_indices null and span_loss_mask
false. Do not retain a valid subset from an otherwise unresolved annotation.
Classification supervision remains available independently.

Reuse `src.alignment.segmented_to_raw` and `encode_aligned`. Nonspace-changing
segmentation also masks the entire auxiliary row. Raw resolved intervals remain
available separately for provenance. Special/padding tokens are -100. Existing
alignment masks reconstruction failures and a positive row with no positives
retained after truncation. For partially retained evidence, visible token labels
remain usable under the existing alignment semantics; truncation is reported,
not interpreted as complete evidence recovery. This preparation does not alter
shared alignment or training code.

## Split Hygiene

Preserve all official dev records in original order, including duplicates,
unusable spans, and any protected overlap. Only derived train membership changes.
Canonical exact identity is existing NFC/lower/whitespace normalization.

Exclude train exact matches to protected dev/test; all members of a conflicting
train exact-label group; and repeated train texts after the first source-order
record. Thus conflict groups have no retained representative. Follow all edges
in the existing receipt `near_duplicate_candidates.csv` with columns
`left_group_sha256,right_group_sha256,jaccard`. Require its audited completed
scan, NFC/lower profile, matching edge count, unique valid hash pairs, finite
scores, and scores at or above its verified threshold (0.90 at receipt).
Connected components are transitive, including opaque external intermediate
hashes. Drop train components touching dev/test; do not inspect external texts.

Union identical NFC/lower/whitespace model_text hashes as well, so segmentation
cannot reintroduce protected collisions, including mixed near/segmentation paths.
Drop conflicting train model-input groups and keep only the first repeated
model input. Blank train inputs are excluded. All reasons are nonexclusive and
are recorded against train source row IDs/hashes, without protected examples,
protected row IDs, or protected text hashes in audit exports.

Read test with streaming `csv.DictReader`; access only `record['review']`.
Compute canonical raw and PyVi-segmented hashes solely for leakage prevention,
discard text, and export no test records/examples. PyVi here is a hygiene
transformation only: no test PhoBERT BPE, lengths, alignment, predictions, or
class/span/metadata analysis. Whole-file test SHA-256 integrity checks are byte
hashing, not label consumption. No new test snapshot or derived test is written.

## CPU Census And Provenance

Use the locally cached PhoBERT tokenizer and pinned revision from the existing
full_dev_v1 configuration, offline and without loading encoder weights. Record
model revision, package versions, vocabulary/BPE/config and PyVi resource hashes.
Verify original delivered files and receipt snapshots against the manifest,
bind the receipt audit and edge CSV hashes, and recheck read-only dependencies
before publishing new outputs. Abort on concurrent changes to dependencies;
do not revert or overwrite another agent's work. The original receipt did not
hash its edge CSV, so schema/count/threshold validation cannot prove a historical
cryptographic binding; this preparation freezes the observed edge hash.

Tokenize and align every original train/dev row. Aggregate both original and
derived views, with ALL and each native class separately. Report raw projection
coverage, missing/empty/masked annotations, usable empty/positive span rows,
positive/supervised tokens, alignment issues, full lengths, and truncation at
128 and 256 tokens including specials. The pinned encoder has 258 position
embeddings with pad ID 1, hence a 256-token input ceiling. Do not treat the
receipt's exploratory 512-token length statistic as a supported model setting.
This census does not choose an experiment length using test data.

Derived `train.jsonl` / `dev.jsonl` hashes and the original source hashes are
recorded in `manifest.json` and `preparation.json`. The census CSV contains
train/dev IDs, hashes, categories and diagnostics, never raw examples. No tensor
cache is created and no existing cache is reused or modified.

## Verification And Limits

Run in the existing environment with bytecode writes disabled:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_vicorpreviews_preparation.py -v
.\.venv\Scripts\python.exe -B tools/prepare_vicorpreviews_v1.py
```

Tests cover missing versus empty spans, repeated/overlapping/duplicate phrases,
whole-row masks, raw transformations/placeholders, native-label validation,
exact and transitive near/model-input guards, complete dev preservation, test
field-access isolation, unsupported test tokenization, and write-once outputs.
Real local PhoBERT synthetic checks complement the executed full census.

Annotation guidelines, occurrence conventions and native ontology definitions
remain unavailable. Audited approximate near edges cannot rule out all semantic
overlap. Usable offsets are not a claim of faithful explanations. Official dev
is not deduplicated; disclose this when reporting future metrics. Any native
adaptation must be reported separately from zero-shot transfer, with matched
supervision/length/seed controls and a locked protocol before test evaluation.
No GPU training, checkpoint selection, test evaluation, or performance claim is
part of this preparation.
