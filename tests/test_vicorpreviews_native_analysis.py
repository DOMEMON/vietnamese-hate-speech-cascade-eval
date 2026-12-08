import unittest

import numpy as np

from tools.analyze_aux_ablation import metrics
from tools.analyze_vicorpreviews_native import (
    ARMS, SEEDS, calibration, cluster_bootstrap, draw_group_weights, group_design, score_matrices, span_details,
)


class NativeAnalysisTests(unittest.TestCase):
    def test_vectorized_confusion_metrics_match_reference(self):
        reference = metrics([0, 0, 1, 1, 2, 2], [0, 1, 0, 2, 1, 2])
        v = score_matrices(reference["confusion_matrix"])
        self.assertEqual(v[0], reference["macro_f1"])
        np.testing.assert_allclose(v[2:5], reference["precision"])
        np.testing.assert_allclose(v[5:8], reference["recall"])
        np.testing.assert_allclose(v[8:11], reference["f1"])
        self.assertEqual(v[11], 0.5)
        self.assertEqual(v[12], 0.25)

    def test_cluster_sampling_never_splits_duplicate_or_mixed_gold_groups(self):
        gold = np.asarray([0, 0, 0, 1, 1, 2, 2])
        inverse, members, strata = group_design(gold, ["a", "a", "b", "c", "d", "d", "e"])
        rng = np.random.default_rng(13)
        for _ in range(20):
            weights = draw_group_weights(strata, len(members), rng)
            row_weights = weights[inverse]
            self.assertEqual(row_weights[0], row_weights[1])
            self.assertEqual(row_weights[4], row_weights[5])
            self.assertEqual(sum(weights), len(members))

    def test_identical_checkpoint_arrays_have_exact_zero_paired_intervals(self):
        gold = np.asarray([0, 0, 1, 1, 2, 2])
        predictions = {(a, s): np.asarray([0, 1, 1, 0, 2, 1]) for a in ARMS for s in SEEDS}
        groups = ["a", "a", "b", "c", "d", "e"]
        first = cluster_bootstrap(gold, groups, predictions, 100, 131017)
        self.assertEqual(first, cluster_bootstrap(gold, groups, predictions, 100, 131017))
        for interval in first["mean_over_fixed_seeds"].values():
            self.assertEqual(interval, [0.0, 0.0])
        self.assertEqual(first["groups"], 5)

    def test_calibration_perfect_predictions_and_bad_probabilities(self):
        result = calibration(np.asarray([0, 1, 2]), np.eye(3))
        self.assertEqual(result["multiclass_brier"], 0)
        self.assertEqual(result["ece_equal_width_10_bins"], 0)
        self.assertEqual(result["negative_log_likelihood"], 0)
        self.assertIsNone(result["mean_confidence_on_wrong"])
        with self.assertRaises(ValueError):
            calibration(np.asarray([0, 1, 2]), np.ones((3, 3)))

    def test_span_quality_separates_coverage_and_overprediction(self):
        records = [{"gold_available": True, "gold_raw_indices": [0, 1, 2], "predicted_raw_indices": [0, 1, 3, 4],
                    "retained_raw_indices": [0, 1, 3, 4], "native_main_gold": 1},
                   {"gold_available": False, "gold_raw_indices": None, "predicted_raw_indices": [], "native_main_gold": 2}]
        s = span_details(records)
        self.assertEqual(s["positive_gold_rows"], 1)
        self.assertEqual(s["positive_only_mean_precision"], 0.5)
        self.assertAlmostEqual(s["positive_only_mean_recall"], 2 / 3)
        self.assertEqual(s["mean_coverage_only_character_f1_upper_bound"], 0.8)
        self.assertAlmostEqual(s["mean_predicted_to_gold_character_count_ratio"], 4 / 3)


if __name__ == "__main__":
    unittest.main()
