Online Resource 1
Evaluating Vietnamese Hate and Offensive Speech Detection:
Benchmark Overlap and Cross-Domain Label Transfer

This archive contains aggregate research outputs, not individual comments,
row-level predictions, model weights or redistributed source corpora.
All scores are fractions unless a column or caption indicates otherwise.

Five-seed development comparisons
---------------------------------
Seeds in analysis order: 42, 2024, 3407, 1234, 5678.
Social = ViHSD. Work = ViCorpReviews. Domain pairs are SOURCE to DESTINATION.

epoch_selection.csv: selected epoch for each of the 25 fits. Five Work PAC
fits contribute to both the transfer and the workplace analyses.
confusion_by_seed.csv: count matrices for the four directions and five seeds.
Each reference row has one support count and three predicted counts.
dev_transfer.csv: metrics computed separately from each matrix. Compute
sample SD over the five seed-level scores, not a pooled confusion matrix.
dev_errors.csv: change in error counts (cross-domain minus native) for each
destination and seed. Columns 3 to 5 sum to column 6, not to a change in F1.
dev_models.csv: ViCorpReviews development scores (2,120 rows) and fraction
using XLM-R. The 20% main system is phobert_linear_20_soft. AURC here ranks
by entropy only. The random comparator samples each row independently with
probability 0.20 (NumPy default_rng, 20000 plus the training seed).
dev_transitions.csv: changes relative to each cascade's own first stage.
Class vectors are in CLEAN, OFFENSIVE, HATE order. Repeated predictions
are not distinct comments.
dev_calibration.csv: temperatures (T) and gate thresholds (tau). Thresholds
use natural-log entropy of raw first-stage probabilities.
dev_cascade_contrasts.csv: main system minus each named comparator.
delta, lo and hi are the mean Macro-F1 difference and its paired 95%
percentile interval. Figure 3 multiplies these numbers by 100. The bootstrap
uses 5,000 group draws (seed 202611233), stratifying by the set of reference
labels per normalized text. The 2,118 groups and fitted models are shared
across a comparison. These intervals do not correct for development reuse.

Release audit and earlier three-seed results
--------------------------------------------
exact_overlap.csv: for the directional text audit use profile nfc_lower and
the overlapping_rows field on the query side. shared_unique_texts counts
strings rather than rows. The historical ViHSD test subset instead uses
whitespace-normalized preprocessed text.
cross_corpus_ontology.csv: earlier cross-corpus and native results. The two
PAC families are vihsd_pac and vicorp_phobert_pac. Their training procedures
differed and the test sets had been examined before the matched analysis.
matched_aux_controls_summary.csv and matched_aux_shc_22_funcs.csv: earlier
auxiliary comparisons. m0, mt, ms, mts, tperm, srand denote sentence only,
targets, spans, both, permuted targets with real spans, and randomized spans
with real targets. shc denotes the retained Vietnamese functional subset.
online_ood_escalation_shift.csv: observed call rates under domain shift;
temperature scaling only on routed rows in the soft rule.
cal_controlled_arms.csv and cal_controlled_contrasts.csv: earlier workplace
test results and conditional paired contrasts. allcal uses calibrated
probabilities on both paths. The random route is Bernoulli, not a quota.
dev_thresholds_and_temperatures.json: earlier three-seed settings ONLY.
cal_abstention_summary.csv and mask_overlap_by_seed.csv: abstention metrics
and intersections with routing masks; no labels were corrected by abstention.

Figures
-------
Run python plot_results.py from the extracted archive with NumPy and
Matplotlib installed to write figures/Fig2.pdf and figures/Fig3.pdf.
Figure 1 is the vector architecture diagram in the manuscript source.
All results in this archive are descriptive. The two panels must not be
pooled as independent repetitions or relabelled as a new test evaluation.
