import copy
import unittest

import torch
import torch.nn.functional as F

from src.model import joint_loss
from src.reference_calibration import ARMS, class_weights, master_config, resolved, stopping, validate_values
from tools.run_reference_calibration import nested_equal, probability_diagnostics


def history(scores):
    return [{"primary_dev": {"macro_f1": s}} for s in scores]


class CalibrationTests(unittest.TestCase):
    def test_strict_ties_stop_after_three(self):
        self.assertFalse(stopping(history([.7, .7, .7]), 3))
        self.assertTrue(stopping(history([.7, .7, .7, .7]), 3))

    def test_improvement_resets_patience(self):
        self.assertFalse(stopping(history([.7, .6, .6, .71, .6, .6]), 3))
        self.assertTrue(stopping(history([.7, .6, .6, .71, .6, .6, .6]), 3))

    def test_fixed_horizon_never_early_stops(self):
        self.assertFalse(stopping(history([.9, .8, .7, .6, .5]), None))
        self.assertFalse(stopping([], 3))

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            stopping(history([float("nan")]), 3)

    def test_arm_scope(self):
        c = master_config()
        self.assertEqual(len(c["seeds"]) * len(ARMS), 9)
        for arm in ARMS:
            full, smoke = resolved(c, arm), resolved(c, arm, True)
            self.assertEqual(full["dropout"], .2)
            self.assertEqual(full["max_length"], 256)
            self.assertEqual(smoke["epochs"], 4)
        self.assertEqual(resolved(c, "a2")["rdrop_alpha"], 0)

    def test_weighting_activation_and_ce_never_weighted(self):
        c = master_config()
        counts = torch.tensor([100., 30., 30.])
        for arm in ("a0", "a1"):
            b = resolved(c, arm)
            self.assertIsNone(class_weights(b, counts, 3, "cpu"))
            w = class_weights(b, counts, 4, "cpu")
            self.assertLess(w[0], w[1])
            self.assertAlmostEqual(float(w.mean()), 1.)
        self.assertIsNone(class_weights(resolved(c, "a2"), counts, 15, "cpu"))

    def test_zero_rdrop_matches_two_forward_ce_and_gradients(self):
        x = torch.tensor([[.1, .3, .6], [.2, .7, -.1]], requires_grad=True)
        y = torch.tensor([[.2, .2, .8], [.1, .9, -.2]], requires_grad=True)
        labels = torch.tensor([2, 1])
        actual = joint_loss({"main": x}, {"main": y}, {"main_labels": labels}, {"rdrop_alpha": 0.})
        expected = (F.cross_entropy(x, labels) + F.cross_entropy(y, labels)) / 2
        self.assertTrue(torch.equal(actual, expected))
        ga = torch.autograd.grad(actual, (x, y), retain_graph=True)
        ge = torch.autograd.grad(expected, (x, y))
        for a, b in zip(ga, ge):
            self.assertTrue(torch.allclose(a, b))

    def test_native_alignment(self):
        rows = [{"row_id": "a", "main_label": 0}, {"row_id": "b", "main_label": 1}]
        values = {"input_ids": torch.zeros(2, 256, dtype=torch.long),
                  "attention_mask": torch.ones(2, 256, dtype=torch.long), "main_labels": torch.tensor([0, 1])}
        validate_values(values, rows)
        broken = copy.deepcopy(values)
        broken["main_labels"][0] = 2
        with self.assertRaises(ValueError):
            validate_values(broken, rows)

    def test_calibration_diagnostics(self):
        rows = [{"gold": 0, "prediction": 0, "probabilities": [1., 0., 0.]},
                {"gold": 1, "prediction": 1, "probabilities": [0., 1., 0.]}]
        self.assertEqual(probability_diagnostics(rows), {"ece_15_bins": 0., "brier_multiclass": 0., "nll": 0.})
        rows[0]["probabilities"] = [.9, .9, 0.]
        with self.assertRaises(ValueError):
            probability_diagnostics(rows)

    def test_nested_recovery_comparison(self):
        a = {"model": [torch.tensor([1, 2])], "step": 1}
        nested_equal(a, copy.deepcopy(a))
        b = copy.deepcopy(a)
        b["model"][0][0] = 9
        with self.assertRaises(ValueError):
            nested_equal(a, b)


if __name__ == "__main__":
    unittest.main()
