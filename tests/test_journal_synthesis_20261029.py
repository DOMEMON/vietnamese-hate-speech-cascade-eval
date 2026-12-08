import unittest

import numpy as np

from tools.synthesize_journal_20261029 import curve_stats, describe, error_cohort, paired, prediction_arrays, verify_score
from tools.analyze_aux_ablation import SEEDS, metrics


class JournalSynthesisTests(unittest.TestCase):
    def test_sample_sd(self):
        self.assertEqual(describe([1, 2, 3]), {"mean": 2, "sample_sd": 1})

    def test_prediction_alignment(self):
        rows = [dict(row_id=k, gold=c, group_id=k, prediction=c, probabilities=np.eye(3)[c].tolist())
                for k, c in (("b", 1), ("a", 0), ("c", 2))]
        ref, gold, pred, _ = prediction_arrays(rows)
        np.testing.assert_array_equal(gold, [0, 1, 2])
        np.testing.assert_array_equal(prediction_arrays(rows[::-1], ref)[2], pred)
        with self.assertRaises(ValueError):
            prediction_arrays(rows + rows[:1])
        rows[0]["gold"] = 0
        with self.assertRaises(ValueError):
            prediction_arrays(rows, ref)

    def test_probabilities_must_match_prediction(self):
        with self.assertRaises(ValueError):
            prediction_arrays([dict(row_id="a", gold=0, group_id="g", prediction=1, probabilities=[1, 0, 0])])

    def test_curve_selection_earliest_best(self):
        history = [dict(epoch=i, primary_dev={"macro_f1": v}) for i, v in enumerate([.5, .6, .7, .8, .8], 1)]
        result = dict(best_epoch=4, primary_dev={"macro_f1": .8})
        self.assertEqual(curve_stats(history, result)["best_epoch"], 4)
        result["best_epoch"] = 5
        with self.assertRaises(ValueError):
            curve_stats(history, result)

    def test_persistent_error_intersection(self):
        gold = np.array([0, 1, 2])
        stats, mask = error_cohort(gold, [np.array([1, 0, 2]), np.array([2, 0, 2])])
        self.assertEqual(stats["wrong_all"], 2)
        self.assertEqual(stats["same_wrong_label"], 1)
        self.assertEqual(stats["stable_boundaries"]["OFFENSIVE->CLEAN"], 1)
        self.assertEqual(error_cohort(gold, [np.array([0, 0, 2])], mask)[0]["wrong_all"], 1)

    def test_paired_transitions(self):
        gold = np.array([0, 1, 2])
        control = {s: np.array([0, 0, 2]) for s in SEEDS}
        candidate = {s: gold for s in SEEDS}
        result = paired(gold, candidate, control)
        self.assertEqual(result["wins"], 3)
        self.assertEqual(result["stable_rescues_all_three"], 1)
        self.assertEqual(result["stable_regressions_all_three"], 0)

    def test_saved_class_metrics(self):
        score = metrics([0, 1, 2], [0, 0, 2])
        saved = {k: score[k] for k in ("macro_f1", "accuracy", "confusion_matrix")}
        saved["per_class"] = [dict(label=c, support=score["support"][c], **{k: score[k][c] for k in ("precision", "recall", "f1")}) for c in range(3)]
        verify_score(score, saved)
        saved["per_class"][1]["recall"] = 1
        with self.assertRaises(ValueError):
            verify_score(score, saved)


if __name__ == "__main__":
    unittest.main()
