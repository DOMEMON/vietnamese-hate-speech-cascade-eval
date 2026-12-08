import unittest

import numpy as np

from tools.analyze_linear_span_consistency import consistency, presence_policy


class ConsistencyTests(unittest.TestCase):
    def test_policy_uses_only_predictions_and_keeps_missing_projection(self):
        probs = [[.6, .3, .1], [.6, .1, .3], [.6, .3, .1], [.1, .2, .7]]
        rows = [{'predicted_raw_indices': [1]}, {'predicted_raw_indices': [1]},
                {'predicted_raw_indices': None}, {'predicted_raw_indices': []}]
        np.testing.assert_array_equal(presence_policy(probs, rows), [1, 2, 0, 2])
        with self.assertRaises(ValueError):
            presence_policy([[float('nan'), 0, 1]], rows[:1])

    def test_unknown_gold_still_supports_prediction_agreement_not_gold_relation(self):
        rows = [{'native_main_gold': 1, 'gold_available': False, 'gold_raw_indices': None,
                 'predicted_raw_indices': [1]}]
        result = consistency([0], rows)
        self.assertEqual(result['counts']['clean_with_span'], 1)
        self.assertEqual(result['prediction_disagreement_rate'], 1)
        self.assertEqual(result['gold_relation_known_supported_only'], {})

    def test_projection_failure_is_excluded_instead_of_empty(self):
        rows = [{'native_main_gold': 2, 'gold_available': True, 'gold_raw_indices': [1],
                 'predicted_raw_indices': None},
                {'native_main_gold': 1, 'gold_available': True, 'gold_raw_indices': [1],
                 'predicted_raw_indices': []}]
        result = consistency([2, 1], rows)
        self.assertEqual(result['counts']['projection_unavailable'], 1)
        self.assertEqual(result['counts']['projection_supported'], 1)
        self.assertEqual(result['counts']['harmful_without_span'], 1)


if __name__ == '__main__':
    unittest.main()
