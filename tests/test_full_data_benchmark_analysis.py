import unittest

import numpy as np

from tools.analyze_full_data_benchmark import complementarity, learning_diagnostics, persistent_rescues


class BenchmarkAnalysisTests(unittest.TestCase):
    def test_rescue_and_regression_are_distinct(self):
        gold = np.array([0, 1, 2, 1])
        a, b = np.array([0, 0, 2, 0]), np.array([0, 1, 0, 2])
        r = complementarity(gold, a, b)
        self.assertEqual([r[k] for k in ('both_correct','rescued','regressed','both_wrong')], [1,1,1,1])
        self.assertEqual(r['net_correct'], 0)
        self.assertEqual(r['gold_oracle_accuracy'], .75)
        self.assertTrue(r['oracle_is_not_a_real_system'])

    def test_ever_rescued_does_not_mean_one_model_rescues_all(self):
        gold = np.array([0,1,2])
        pred = [np.array([0,0,0]), np.array([2,1,0]), np.array([2,0,2])]
        r = persistent_rescues(gold, np.ones(3,dtype=bool), pred)
        self.assertEqual(r['ever_correct'], 3)
        self.assertEqual(r['correct_all_three'], 0)

    def test_learning_epoch_differences_not_a_causal_drw_claim(self):
        h = [{'primary_dev':{'macro_f1':x}} for x in [.70,.78,.77,.76,.775]]
        r = learning_diagnostics(h)
        self.assertAlmostEqual(r['epoch4_minus_epoch3'], -.01)
        self.assertAlmostEqual(r['epoch5_minus_epoch4'], .015)
        self.assertAlmostEqual(r['best_drw_minus_best_pre_drw'], -.005)
        self.assertFalse(r['epoch5_selected'])
        self.assertTrue(r['drw_is_not_isolated'])

    def test_bad_cohort_alignment_rejected(self):
        with self.assertRaises(ValueError):
            persistent_rescues(np.array([0,1,2]), np.array([True]), [np.array([0,1,2])])


if __name__ == '__main__':
    unittest.main()
