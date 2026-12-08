import unittest

import numpy as np

from tools.analyze_aux_ablation import SEEDS
from tools.analyze_linear_span import ARMS, cohort_summary, input_groups, paired_bootstrap, span_associations


class LinearSpanAnalysisTests(unittest.TestCase):
    def test_input_collisions_merge_transitively_without_padding(self):
        rows = [{'group_id': 'a'}, {'group_id': 'b'}, {'group_id': 'b'}, {'group_id': 'c'}]
        ids = [[1, 2, 9], [1, 2, 8], [3, 4, 0], [3, 4, 7]]
        result = input_groups(rows, ids, [[1, 1, 0]] * 4)
        self.assertEqual(len(set(result)), 1)
        with self.assertRaises(ValueError):
            input_groups(rows, ids, [[0, 0, 0]] * 4)

    def test_bootstrap_maps_candidate_direction_and_stays_paired(self):
        gold = np.array([0, 0, 1, 1, 2, 2])
        predictions = {(a, s): gold.copy() for a in ARMS for s in SEEDS}
        for s in SEEDS:
            predictions['l0', s] = np.array([1, 1, 2, 2, 0, 0])
        result = paired_bootstrap(gold, list('abcdef'), predictions, 100, 20)
        self.assertEqual(result['mean_over_fixed_seeds']['macro_f1'], [1, 1])
        same = {(a, s): gold.copy() for a in ARMS for s in SEEDS}
        self.assertEqual(paired_bootstrap(gold, list('abcdef'), same, 100, 20)['mean_over_fixed_seeds']['macro_f1'], [0, 0])
        del same['ls', 42]
        with self.assertRaises(ValueError):
            paired_bootstrap(gold, list('abcdef'), same, 100, 20)

    def test_single_class_cohort_has_no_misleading_macro_f1(self):
        gold = np.array([0, 1, 2])
        predictions = {(a, s): gold.copy() for a in ARMS for s in SEEDS}
        result = cohort_summary(gold, predictions, [1, 0, 0])
        self.assertEqual(result['support'], [1, 0, 0])
        self.assertIsNone(result['arms']['ls']['macro_f1'])
        self.assertIsNone(result['arms']['ls']['recall']['HATE'])
        self.assertEqual(result['arms']['ls']['accuracy']['mean'], 1)

    def test_span_improvement_is_separate_from_classification_regression(self):
        old = [{'row_id': 'a', 'gold_available': True, 'gold_raw_indices': [0, 1], 'predicted_raw_indices': []}]
        new = [dict(old[0], predicted_raw_indices=[0, 1])]
        result = span_associations([1], [1], [0], old, new)
        self.assertEqual(result['regressed']['rows'], 1)
        self.assertEqual(result['regressed']['span_f1_improved'], 1)
        self.assertEqual(result['regressed']['mean_ls_character_f1'], 1)
        self.assertEqual(result['rescued']['rows'], 0)

    def test_span_associations_exclude_unknown_empty_and_failed_gold(self):
        old = [{'row_id': 'a', 'gold_available': False, 'gold_raw_indices': None, 'predicted_raw_indices': []},
               {'row_id': 'b', 'gold_available': True, 'gold_raw_indices': [], 'predicted_raw_indices': []},
               {'row_id': 'c', 'gold_available': True, 'gold_raw_indices': [0], 'predicted_raw_indices': None}]
        result = span_associations([0, 0, 1], [0, 0, 1], [0, 0, 1], old, old)
        self.assertEqual(sum(v['rows'] for v in result.values()), 0)
        wrong = [dict(old[0], row_id='changed'), *old[1:]]
        with self.assertRaises(ValueError):
            span_associations([0, 0, 1], [0, 0, 1], [0, 0, 1], old, wrong)


if __name__ == '__main__':
    unittest.main()
