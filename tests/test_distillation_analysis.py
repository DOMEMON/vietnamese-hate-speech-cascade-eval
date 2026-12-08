import unittest

import numpy as np
import torch

from tools.analyze_distillation_20261109 import probability_fidelity, retention, train_signal


class DistillationAnalysisTests(unittest.TestCase):
    def test_retention_distinguishes_teacher_help_and_harm(self):
        gold = np.array([0, 1, 2, 1, 0])
        base = np.array([0, 0, 2, 0, 0])
        teacher = np.array([0, 1, 1, 2, 1])
        student = np.array([1, 1, 1, 1, 0])
        r = retention(gold, base, teacher, student)
        self.assertEqual(r['teacher_rescues_over_baseline']['rows'], 1)
        self.assertEqual(r['teacher_rescues_over_baseline']['student_correct'], 1)
        self.assertEqual(r['teacher_regressions_vs_baseline']['rows'], 2)
        self.assertEqual(r['teacher_regressions_vs_baseline']['student_correct'], 1)
        self.assertEqual(r['student_regressions_on_teacher_correct_rows'], 1)
        self.assertEqual(r['student_regressions_matching_teacher_wrong_label'], 1)
        self.assertEqual(r['student_only_rescues_both_baseline_and_teacher_wrong'], 1)

    def test_empty_opportunity_has_no_success_rate(self):
        a = np.array([0, 1, 2])
        r = retention(a, a, a, a)
        self.assertIsNone(r['teacher_rescues_over_baseline']['student_accuracy'])

    def test_misaligned_cases_rejected(self):
        with self.assertRaises(ValueError):
            retention(np.array([0, 1]), np.array([0]), np.array([0, 1]), np.array([0, 1]))

    def test_fidelity_zero_for_identical_distributions(self):
        p = np.array([[1., 0., 0.], [.2, .3, .5]])
        r = probability_fidelity(p, p)
        self.assertEqual(r['mean_kl_teacher_to_model_T1'], 0.)
        self.assertEqual(r['mean_l1_T1'], 0.)
        self.assertTrue(r['not_the_training_KD_loss'])

    def test_invalid_probability_rows_rejected(self):
        with self.assertRaises(ValueError):
            probability_fidelity(np.ones((2, 3)), np.ones((2, 3)))

    def test_train_temperature_softens_without_new_labels(self):
        rows = [{'row_id': str(i), 'main_label': i} for i in range(3)]
        a = {'rows': rows, 'logits': torch.eye(3)*10}
        r = train_signal(a, a)
        self.assertEqual(r['all']['teacher_argmax_label_agreement'], 1.)
        self.assertGreater(r['all']['mean_entropy_T2'], r['all']['mean_entropy_T1'])
        self.assertTrue(r['in_sample_teacher_targets'])
        self.assertFalse(r['student_train_predictions_available'])

    def test_train_teacher_row_order_must_match(self):
        a = {'rows': [{'main_label': i} for i in range(3)], 'logits': torch.eye(3)}
        b = dict(a, rows=list(reversed(a['rows'])))
        with self.assertRaises(ValueError):
            train_signal(a, b)


if __name__ == '__main__':
    unittest.main()
