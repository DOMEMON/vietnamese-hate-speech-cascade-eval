import unittest

import numpy as np

from tools.analyze_aux_ablation import metrics
from tools.analyze_boundary_contrast import boundary_counts, evaluate_screen, paired_analysis


class BoundaryAnalysisTests(unittest.TestCase):
    def test_direction_counts_are_not_collapsed(self):
        score = {'confusion_matrix': [[9, 2, 1], [4, 8, 3], [5, 6, 7]]}
        result = boundary_counts(score)
        self.assertEqual(result['CLEAN->OFFENSIVE'], 2)
        self.assertEqual(result['OFFENSIVE->CLEAN'], 4)
        self.assertEqual(result['clean_off_crossings'], 6)
        self.assertEqual(result['harmful_to_clean'], 9)
        self.assertEqual(result['predicted_offensive'], 16)

    def test_identical_predictions_zero_intervals(self):
        gold = np.tile([0, 1, 2], 6)
        predictions = {(a, s): gold.copy() for a in ('r0', 'r2') for s in (42, 2024, 3407)}
        result = paired_analysis(gold, list(map(str, range(len(gold)))), predictions, 'r2', 'r0', 100)
        self.assertEqual(result['mean'], 0)
        self.assertEqual(result['wins'], 0)
        self.assertEqual(result['conditional_cluster_bootstrap']['mean_over_fixed_seeds']['macro_f1'], [0, 0])

    def test_class_harm_fails_otherwise_good_screen(self):
        def arm(macro, crossings, recall):
            return {'macro_f1': {'mean': macro}, 'by_seed': {str(s): macro for s in (42, 2024, 3407)},
                    'boundaries': {'clean_off_crossings': {'mean': crossings}},
                    'classes': {name: {'recall': {'mean': v}} for name, v in zip(('CLEAN', 'OFFENSIVE', 'HATE'), recall)}}
        summary = {'r0': arm(.7, 100, (.9, .6, .8)), 'r1': arm(.7, 100, (.9, .6, .8)),
                   'r2': arm(.71, 80, (.92, .56, .82))}
        rules = {'macro_gain_vs_both': .005, 'wins_vs_both': 2, 'clean_off_error_reduction_vs_r0': .1,
                 'max_clean_fpr_increase': .005, 'max_off_hate_recall_drop': .01}
        result = evaluate_screen(summary, rules)
        self.assertFalse(result['passed'])
        self.assertFalse(result['checks']['offensive_recall_guard'])
        self.assertTrue(result['checks']['macro_gain_vs_r0'])
        self.assertTrue(result['checks']['clean_off_reduction'])


if __name__ == '__main__':
    unittest.main()
