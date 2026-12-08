# ViTHSD Integrity and Overlap Audit

Audit date: 2026-10-09  
Scope: read-only integrity, schema, label-count, exact-text overlap, and approximate near-duplicate checks. No training or test inference was run.

## Source verification

The files under `dataset/vithsd/` are the expected ViTHSD CSV splits from `sonlam1102/vithsd`, pinned to revision `b7634be9c1fecfe8cb94bd71927adf523a875ef4`. Their SHA-256 hashes match both the source manifest and the isolated copies under `data/raw/vithsd/`:

| Split | Rows | Bytes | SHA-256 |
|---|---:|---:|---|
| Train | 7,000 | 640,343 | `130B9BDEF755C5C18F62058566444A85E592F403CFDF0B2353EF89DD9EA9C324` |
| Dev | 1,201 | 111,019 | `F90BDEEDAA096FFD6B4A1E9ACADE173B14D411D58949114F9811EFBE9592B242` |
| Test | 1,800 | 160,143 | `27B051DC48BE91EF6F9683709E32239EA9CF60205666121530319EE71B9ECBD6` |

Each split has the columns `Unnamed: 0`, `content`, `individual`, `groups`, `religion/creed`, `race/ethnicity`, and `politics`. Treat `Unnamed: 0` as a source row index, not a model feature. One test row has empty `content`; all other rows have non-empty text.

The five target columns are separate target-specific labels. Their encoded meanings are `0 = NORMAL` (target absent), `1 = CLEAN` (target present without offensive/hateful language), `2 = OFFENSIVE`, and `3 = HATE`. Do not collapse `0` and `1`, or directly map these labels to the three-class ViHSD labels.

Aggregate label counts across all 10,001 records:

| Target | NORMAL (0) | CLEAN (1) | OFFENSIVE (2) | HATE (3) |
|---|---:|---:|---:|---:|
| Individual | 2,185 | 3,552 | 1,682 | 2,582 |
| Groups | 5,738 | 2,028 | 920 | 1,315 |
| Religion/creed | 9,963 | 17 | 11 | 10 |
| Race/ethnicity | 9,296 | 175 | 221 | 309 |
| Politics | 9,492 | 51 | 113 | 345 |

Several target/label combinations are very sparse. Any journal experiment needs target-wise reporting, class counts, and a predeclared approach to rare labels; a single pooled three-class score would hide this structure.

## Exact overlap findings

Text was compared using Unicode NFC normalization, lowercasing, and collapsed whitespace. These are exact normalized matches; punctuation was retained. This audit reports overlap only and does not remove or rewrite any row.

| ViTHSD split | Matching another ViTHSD split | Rows participating |
|---|---|---:|
| Train | Dev | 51 train rows; 49 dev rows across 49 shared text groups |
| Train | Test | 88 train rows; 84 test rows across 82 shared text groups |
| Dev | Test | 15 rows on each side across 15 shared text groups |

Across the three ViTHSD splits, 137 train rows match a dev or test text; 62 dev rows and 97 test rows participate in at least one cross-split exact-match group. These official split overlaps need resolution before using the supplied test score as an uncontaminated estimate.

The corpus also substantially overlaps the project's historical ViHSD and ViHOS sources:

| ViTHSD split | Exact matches to historical source split | Matching ViTHSD rows |
|---|---|---:|
| Train | ViHSD train | 5,929 |
| Train | ViHSD dev | 445 |
| Train | ViHSD test | 970 |
| Train | ViHOS train | 4,486 |
| Train | ViHOS dev | 537 |
| Train | ViHOS test | 559 |
| Test | ViHSD train | 1,546 |
| Test | ViHSD dev | 98 |
| Test | ViHSD test | 246 |
| Test | ViHOS train | 1,177 |
| Test | ViHOS dev | 137 |
| Test | ViHOS test | 125 |

These are row counts with exact normalized text matches, not independent evidence counts. Some source rows can participate in more than one relation. In particular, training a new system with historical ViHSD/ViHOS training text and scoring on the official ViTHSD test would expose many test comments during training. The datasets must be treated as related corpora, not independent cross-dataset validation.

Across the complete historical ViHSD train/dev/test snapshots, nearly all ViTHSD rows have an exact normalized text match: 6,999/7,000 train rows, 1,201/1,201 dev rows, and 1,799/1,800 test rows. Direct comparison of all CSV rows confirms one non-empty train row without an exact match and one empty-content test row. This supports treating ViTHSD as a new target-oriented annotation/task over the existing ViHSD comment pool, not as an independent new text corpus.

The near-duplicate candidate scan considered 43,132 unique normalized texts, processed all of them, and verified 78 pairs at character 5-gram Jaccard >= 0.90 among LSH candidates. It is approximate and may miss paraphrases or meaning-changing edits such as negation. No near-duplicate pair was automatically excluded.

## Decision before experiments

1. Do not present ViTHSD as an independent external corpus or use its official test to claim cross-dataset generalization over the historical ViHSD/ViHOS work.
2. A journal extension can instead study target-aware prediction over the five target dimensions and four native states. State that it reuses the ViHSD comment pool with target-level annotations; keep the task and labels distinct from the original three-class ViHSD task.
3. Before training, define a group-aware protocol so duplicate comments cannot cross train/dev/test. Given that nearly all ViTHSD rows match historical ViHSD text, disclose this prior text exposure and avoid claims of a fresh independent test. For an independent generalization claim, collect or obtain a separately sampled and annotated corpus.
4. Keep raw downloads and snapshots unchanged. Any candidate split, text normalization, label adapter, or filtered view must be a separate derived artifact with row references and hashes.
5. Review the dataset paper and access terms before redistribution. The repository card says MIT, but gated access conditions still apply.

Machine-readable details are in `dataset_audit.json`, `exact_overlap.csv`, `exact_group_memberships.csv`, `near_duplicate_candidates.csv`, and `proposed_exclusions.csv`. The proposed exclusion file is diagnostic only; it is not an approved training view.
