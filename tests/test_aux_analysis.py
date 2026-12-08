import unittest

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from tools.analyze_aux_ablation import (ARMS, SEEDS, align_predictions, bootstrap,
                                       metrics, sign_flip_diagnostic, transitions)


class AuxiliaryAnalysisTests(unittest.TestCase):
    def test_metrics_match_sklearn_with_missing_predicted_class(self):
        gold = np.asarray([0, 0, 1, 1, 2, 2])
        predicted = np.asarray([0, 0, 0, 0, 2, 0])
        score = metrics(gold, predicted)
        precision, recall, f1, _ = precision_recall_fscore_support(gold, predicted, labels=[0, 1, 2], zero_division=0)
        self.assertAlmostEqual(score["macro_f1"], f1_score(gold, predicted, labels=[0, 1, 2], average="macro", zero_division=0))
        self.assertEqual(score["confusion_matrix"], confusion_matrix(gold, predicted).tolist())
        for name, expected in (("precision", precision), ("recall", recall), ("f1", f1)):
            np.testing.assert_allclose(score[name], expected)

    def test_alignment_orders_by_ids_and_rejects_bad_gold_group_or_duplicates(self):
        rows = [{"row_id": "a", "group_id": "a", "main_label": 1}, {"row_id": "b", "group_id": "b", "main_label": 0}]
        entries = [{"row_id": "b", "group_id": "b", "gold": 0, "prediction": 0},
                   {"row_id": "a", "group_id": "a", "gold": 1, "prediction": 2}]
        self.assertEqual(align_predictions(entries, rows).tolist(), [2, 0])
        for invalid in ([entries[0], entries[0]], [entries[0], dict(entries[1], gold=0)],
                        [entries[0], dict(entries[1], group_id="wrong")]):
            with self.assertRaises(ValueError):
                align_predictions(invalid, rows)

    def test_transition_counts_distinguish_rescue_regression_and_both_wrong(self):
        gold = np.asarray([1, 1, 1, 1])
        result = transitions(gold, np.asarray([0, 1, 0, 1]), np.asarray([1, 0, 2, 1]))["OFFENSIVE"]
        self.assertEqual(result["rescued_exact_class"], 1)
        self.assertEqual(result["regressed_exact_class"], 1)
        self.assertEqual(result["both_wrong"], 1)
        self.assertEqual(result["old_prediction_by_new_prediction"][0][2], 1)

    def test_three_seed_sign_flip_cannot_claim_significance(self):
        result = sign_flip_diagnostic([0.003, 0.004, 0.023])
        self.assertEqual(result["p_two_sided"], 0.25)
        self.assertEqual(result["minimum_possible_two_sided_p"], 0.25)

    def test_paired_bootstrap_identical_arms_have_exact_zero_deltas(self):
        gold = np.asarray([0, 0, 1, 1, 2, 2])
        predictions = {(arm, seed): np.asarray([0, 1, 1, 0, 2, 1]) for arm in ARMS for seed in SEEDS}
        groups = list("abcdef")
        first = bootstrap(gold, groups, predictions, 100, 1711)
        self.assertEqual(first, bootstrap(gold, groups, predictions, 100, 1711))
        for contrast, values in first["contrasts"].items():
            if contrast == "interaction":
                self.assertEqual(values, [0.0, 0.0])
            else:
                self.assertEqual(values["mean_over_fixed_seeds"]["macro_f1"], [0.0, 0.0])
        with self.assertRaises(ValueError):
            bootstrap(gold, list("aabcde"), predictions, 100, 1711)

    def test_invalid_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            metrics([0, 1, 2], [0, 1, 3])


if __name__ == "__main__":
    unittest.main()
