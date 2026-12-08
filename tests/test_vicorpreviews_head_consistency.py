import unittest

from tools.analyze_vicorpreviews_head_consistency import head_consistency


class HeadConsistencyTests(unittest.TestCase):
    def example(self, row_id, gold, prediction, span_gold, span_prediction):
        s = {"row_id": row_id, "group_id": row_id, "split": "dev", "native_main_gold": gold,
             "gold_available": span_gold is not None, "gold_raw_indices": span_gold,
             "predicted_raw_indices": span_prediction}
        p = {"row_id": row_id, "group_id": row_id, "gold": gold, "prediction": prediction}
        return s, p

    def test_classifier_clean_with_positive_auxiliary_prediction_is_counted(self):
        pairs = [self.example("a", 0, 0, [], [1]), self.example("b", 2, 0, [1], [1]),
                 self.example("c", 2, 1, [1], [1]), self.example("d", 1, 1, None, [1])]
        spans, main = zip(*pairs)
        result = head_consistency(spans, main)
        self.assertEqual(result["counts"]["known_empty_main_clean_span_positive"], 1)
        self.assertEqual(result["counts"]["known_positive_main_clean_span_positive"], 1)
        self.assertEqual(result["counts"]["known_positive_supported"], 2)
        self.assertEqual(result["positive_span_f1_by_gold_and_main_prediction"]["2"]["1"]["mean"], 1)

    def test_alignment_checks_reject_gold_or_id_changes(self):
        s, p = self.example("a", 1, 0, [1], [])
        with self.assertRaises(ValueError):
            head_consistency([s], [dict(p, gold=2)])
        with self.assertRaises(ValueError):
            head_consistency([s], [dict(p, row_id="wrong")])


if __name__ == "__main__":
    unittest.main()
