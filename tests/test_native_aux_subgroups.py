import unittest

from tools.analyze_native_aux_dev import span_subgroups


class SpanSubgroupsTests(unittest.TestCase):
    def test_separates_empty_success_from_localization(self):
        rows = [
            {"gold_raw_indices": [1, 2], "predicted_raw_indices": [2, 3]},
            {"gold_raw_indices": [4], "predicted_raw_indices": []},
            {"gold_raw_indices": [], "predicted_raw_indices": []},
            {"gold_raw_indices": [], "predicted_raw_indices": [2]},
            {"gold_raw_indices": [1], "predicted_raw_indices": None},
        ]
        result = span_subgroups(rows)
        self.assertEqual(result["supported_rows"], 4)
        self.assertEqual(result["unsupported_rows"], 1)
        self.assertEqual(result["positive_gold_mean_character_f1"], 0.25)
        self.assertEqual(result["positive_gold_any_prediction_recall"], 0.5)
        self.assertEqual(result["empty_gold_false_positive_rate"], 0.5)
        self.assertEqual(result["empty_prediction_baseline_both_empty_1"], 0.5)

    def test_no_supported_rows_is_not_zero_performance(self):
        result = span_subgroups([{"gold_raw_indices": [], "predicted_raw_indices": None}])
        self.assertIsNone(result["positive_gold_mean_character_f1"])
        self.assertIsNone(result["empty_gold_false_positive_rate"])
        self.assertIsNone(result["empty_prediction_baseline_both_empty_1"])

    def test_empty_gold_only(self):
        result = span_subgroups([{"gold_raw_indices": [], "predicted_raw_indices": []}])
        self.assertIsNone(result["positive_gold_any_prediction_recall"])
        self.assertEqual(result["empty_prediction_baseline_both_empty_1"], 1.0)
        self.assertEqual(result["empty_gold_false_positive_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
