import unittest

import numpy as np

from tools.analyze_content_controls import (
    ARMS, SEEDS, case_comparison, paired_bootstrap, score_vector, verify_score,
)
from tools.analyze_aux_ablation import metrics


class ContentAnalysisTests(unittest.TestCase):
    def test_error_rates_distinguish_wrong_severity_and_missed_harm(self):
        score = metrics([0, 0, 1, 1, 2, 2], [0, 1, 0, 2, 1, 2])
        vector = score_vector(score)
        self.assertEqual(vector[6], 0.5)
        self.assertEqual(vector[7], 0.25)
        self.assertEqual(vector[4], 0.0)
        self.assertEqual(vector[5], 0.5)

    def test_bootstrap_is_paired_and_deterministic_for_identical_arms(self):
        gold = np.asarray([0, 0, 1, 1, 2, 2])
        predictions = {(arm, seed): np.asarray([0, 1, 1, 0, 2, 1]) for arm in ARMS for seed in SEEDS}
        first = paired_bootstrap(gold, list("abcdef"), predictions, 100, 121017)
        self.assertEqual(first, paired_bootstrap(gold, list("abcdef"), predictions, 100, 121017))
        for contrast in first["contrasts"].values():
            for interval in contrast["mean_over_fixed_seeds"].values():
                self.assertEqual(interval, [0.0, 0.0])

    def test_bootstrap_rejects_repeated_groups_and_incomplete_arms(self):
        gold = np.asarray([0, 0, 1, 1, 2, 2])
        predictions = {(arm, seed): gold for arm in ARMS for seed in SEEDS}
        with self.assertRaises(ValueError):
            paired_bootstrap(gold, list("aabcde"), predictions, 100, 1)
        predictions.pop(("srand", 3407))
        with self.assertRaises(ValueError):
            paired_bootstrap(gold, list("abcdef"), predictions, 100, 1)

    def test_stable_rescue_requires_all_seeds_and_severity_is_separate(self):
        gold = np.asarray([1, 2, 0])
        control = np.asarray([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
        candidate = np.asarray([[1, 1, 1], [1, 1, 1], [2, 1, 1]])
        result = case_comparison(gold, control, candidate)
        self.assertEqual(result["OFFENSIVE"]["stable_exact_rescues"], 0)
        self.assertEqual(result["OFFENSIVE"]["stable_harmful_detection_rescues"], 1)
        self.assertEqual(result["HATE"]["stable_harmful_detection_rescues"], 1)
        self.assertEqual(result["CLEAN"]["stable_exact_regressions"], 1)
        self.assertEqual(result["OFFENSIVE"]["net_correct_seed_votes_histogram"]["2"], 1)

    def test_saved_metrics_are_verified_per_class(self):
        score = metrics([0, 1, 2], [0, 0, 2])
        stored = {"confusion_matrix": score["confusion_matrix"], "macro_f1": score["macro_f1"],
                  "accuracy": score["accuracy"], "per_class": [
                      {key: score[key][i] for key in ("precision", "recall", "f1")} for i in range(3)]}
        verify_score(score, stored)
        stored["per_class"][1]["f1"] = 0.1
        with self.assertRaises(ValueError):
            verify_score(score, stored)


if __name__ == "__main__":
    unittest.main()
