Online Resource 1 | Language Resources and Evaluation
Evaluating Vietnamese Hate and Offensive Speech Detection:
Cross-Corpus Overlap, Label Transfer, and Two-Stage Inference
Hoan Bui and Nhat-Tung Le, FPT University, Ho Chi Minh City, Vietnam
Correspondence: Nhat-Tung Le (tungln4@fpt.edu.vn)

All CSVs are aggregate exports, not comments, labels keyed to individual users,
predictions for individual reviews, or licensed corpus files.

exact_overlap.csv: use profile nfc_lower and read the overlapping_rows
column on the queried side, not the shared_unique_texts count.
dev_thresholds_and_temperatures.json: numerical P20 settings per seed,
as exported by the audit. Do not select a threshold on a test corpus.
cross_corpus_ontology.csv: P18 native/cross-source scores; ViHSD no-overlap is
a historical diagnostic, not a prospective holdout.
seahatecheck_22_functions.csv: P18 accuracy by model, function, and binary map.
matched_aux_shc_22_funcs.csv and matched_aux_controls_summary.csv: P19
matched main/target/span/permutation/random controls. Figure 2 uses AnyHarm.
online_ood_escalation_shift.csv: P19 measured call fractions across domains.
latency_profile.json: P19 measured profile (original analysis.json field
true_e2e_latency_rtx5060ti). Streaming times and component sums are distinct.
cal_controlled_arms.csv: P20 full 20-arm workplace comparison.
cal_controlled_contrasts.csv: P20 paired, conditional bootstrap contrasts.
cal_abstention_summary.csv: P20 separate abstention thresholds, AURC and
retained-set metrics. Error capture is a percentage, not corrected predictions.
mask_overlap_by_seed.csv: count-level intersection checks for P19 and P20.

development_screen.csv: workplace development-only feasibility comparisons.

The included plotting script recreates Figures 2 and 3 from these files.
Run python make_result_figures.py with numpy and matplotlib available.
The architecture figure was drawn in diagrams.net; the result figures were
generated with Matplotlib.
The files do not reproduce training or permit independent row-level rescoring.
