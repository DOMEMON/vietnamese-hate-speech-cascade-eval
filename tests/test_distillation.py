import copy
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from src.distillation import (TEACHERS, cache_folder, check_reference_initialization,
    combine_teacher_logits, master_config, objective, parent_config, parent_resolved,
    reference_objective, resolved, run_folder, student_inputs, train_inputs)
from src.train import Tensors
from tools.run_distillation import practical_screen


class DistillationTests(unittest.TestCase):
    def test_scope_is_three_fits_one_setting(self):
        c = master_config()
        self.assertEqual(c["max_full_runs"], len(c["seeds"]))
        self.assertEqual(c["max_worker_seconds"], 18*3600)
        self.assertEqual(c["temperature"], 2.)
        self.assertEqual(c["kd_weight"], .5)
        self.assertFalse(c["test_evaluation_allowed"])
        self.assertFalse(c["parameter_search_allowed"])

    def test_non_kd_recipe_matches_reference(self):
        c = master_config()
        for smoke in (False, True):
            a, b = resolved(c, smoke), parent_resolved(parent_config(), "phobert_linear", smoke)
            for key in ("protocol_id", "data_dir", "output_dir", "smoke_output_dir"):
                a[key] = b[key]
            self.assertEqual(a, b)
            self.assertEqual(a["batch_size"]*a["grad_accum"], 16)

    def test_scope_rejects_full_probe_and_other_teacher(self):
        c = master_config()
        with self.assertRaises(ValueError):
            run_folder(c, 42, False, "zero_kd")
        with self.assertRaises(ValueError):
            cache_folder(c, "phobert_pac", 42)
        with self.assertRaises(ValueError):
            cache_folder(c, TEACHERS[0], 2024, True)

    def test_mixture_then_temperature_not_logit_average(self):
        a = torch.tensor([[4., -1., 0.]])
        b = torch.tensor([[-1., 1., 0.]])
        q = .5*(a.softmax(-1)+b.softmax(-1))
        self.assertTrue(torch.allclose(combine_teacher_logits(a, b, 1.).exp(), q))
        expected = q.sqrt() / q.sqrt().sum(-1, keepdim=True)
        actual = combine_teacher_logits(a, b, 2.).exp()
        self.assertTrue(torch.allclose(actual, expected))
        self.assertFalse(torch.allclose(actual, ((a+b)/4).softmax(-1)))
        self.assertFalse(torch.allclose(actual, .5*((a/2).softmax(-1)+(b/2).softmax(-1))))

    def test_extreme_logits_stable_and_detached(self):
        a = torch.tensor([[10000., -10000., 0.]], requires_grad=True)
        q = combine_teacher_logits(a, -a, 2.)
        self.assertTrue(torch.isfinite(q).all())
        self.assertFalse(q.requires_grad)
        self.assertTrue(torch.allclose(q.logsumexp(-1), torch.zeros(1)))

    def test_bad_teacher_distribution_rejected(self):
        output = {"main": torch.zeros(2, 3)}
        with self.assertRaises(ValueError):
            objective(output, output, torch.tensor([0, 1]), None, 2., 2, torch.zeros(2, 3))
        with self.assertRaises(ValueError):
            combine_teacher_logits(torch.zeros(2, 3), torch.zeros(1, 3), 2.)

    def test_zero_kd_exact_reference_and_gradient(self):
        torch.manual_seed(8)
        a, b = torch.randn(5, 3, requires_grad=True), torch.randn(5, 3, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 0, 1])
        expected = reference_objective({"main": a}, {"main": b}, labels, None, 5., 5)
        actual = objective({"main": a}, {"main": b}, labels, None, 5., 5,
                           torch.full((5, 3), float('nan')), kd_weight=0.)
        self.assertTrue(torch.equal(expected, actual))
        ga = torch.autograd.grad(expected, (a, b), retain_graph=True)
        gb = torch.autograd.grad(actual, (a, b))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(ga, gb)))

    def test_kd_is_teacher_to_student_kl(self):
        a = torch.tensor([[1., 2., -1.]], requires_grad=True)
        b = torch.tensor([[0., 1., 2.]], requires_grad=True)
        q = torch.tensor([[.2, .3, .5]]).log().requires_grad_()
        labels = torch.tensor([1])
        base = reference_objective({"main": a}, {"main": b}, labels, None, 1., 1)
        actual = objective({"main": a}, {"main": b}, labels, None, 1., 1, q)
        kd = .5*sum(F.kl_div((x/2).log_softmax(-1), q.detach(), reduction="sum", log_target=True) for x in (a, b))
        self.assertTrue(torch.allclose(actual, base + .5*4*kd))
        actual.backward()
        self.assertIsNone(q.grad)
        self.assertTrue(torch.isfinite(a.grad).all())

    def check_microbatch(self, weighted, micro):
        torch.manual_seed(42)
        gold = torch.tensor([0, 0, 1, 2, 0])
        weights = torch.tensor([.2, 1.2, 1.6]) if weighted else None
        q = torch.randn(5, 3).log_softmax(-1)
        first, second = torch.randn(5, 3, requires_grad=True), torch.randn(5, 3, requires_grad=True)
        total = float(weights[gold].sum()) if weighted else 5.
        objective({"main": first}, {"main": second}, gold, weights, total, 5, q).backward()
        a, b = first.detach().clone().requires_grad_(), second.detach().clone().requires_grad_()
        for i in range(0, 5, micro):
            objective({"main": a[i:i+micro]}, {"main": b[i:i+micro]}, gold[i:i+micro],
                      weights, total, 5, q[i:i+micro]).backward()
        self.assertTrue(torch.allclose(first.grad, a.grad, atol=1e-7))
        self.assertTrue(torch.allclose(second.grad, b.grad, atol=1e-7))

    def test_weighted_microbatch_one(self):
        self.check_microbatch(True, 1)

    def test_weighted_short_final_microbatch(self):
        self.check_microbatch(True, 2)

    def test_unweighted_microbatch(self):
        self.check_microbatch(False, 2)

    def test_student_refuses_teacher_row_reordering(self):
        rows = [{"row_id": "a", "group_id": "a", "main_label": 0},
                {"row_id": "b", "group_id": "b", "main_label": 1}]
        values = {"input_ids": torch.zeros(2, 2, dtype=torch.long)}
        with patch("src.distillation.clone_inputs", return_value=({"train": rows, "dev": []}, {"train": Tensors(values)})), \
             patch("src.distillation.validate_cache", return_value={"rows": list(reversed(rows)), "logits": torch.zeros(2, 3)}):
            with self.assertRaises(ValueError):
                student_inputs(master_config(), 42)

    def test_train_reader_does_not_open_dev_or_test_tensor(self):
        c = master_config()
        row = {"row_id": "a", "group_id": "a", "main_label": 0}
        values = {"input_ids": torch.zeros(1, 256, dtype=torch.long),
                  "attention_mask": torch.ones(1, 256, dtype=torch.long), "main_labels": torch.zeros(1, dtype=torch.long)}
        bundle = {"test_loaded": False, "splits": {
            "train": {"path": "data/processed/distillation_v1/phobert/train.pt", "sha256": "TRAIN", "rows": [row]},
            "dev": {"path": "DO_NOT_OPEN_DEV.pt", "sha256": "DEV", "rows": []}}}
        with patch("src.distillation.read_json", return_value=bundle), \
             patch("src.distillation.sha256", return_value="TRAIN"), \
             patch("src.distillation.torch.load", return_value=values) as load:
            rows, _ = train_inputs(c, TEACHERS[0])
            self.assertEqual(rows, [row])
            self.assertEqual(load.call_count, 1)
            self.assertEqual(load.call_args.args[0].name, "train.pt")

    def test_reference_mismatch_is_not_silently_retrained(self):
        c = master_config()
        expected = parent_resolved(parent_config(), "phobert_linear")
        m = {"config": resolved(c)}
        for key in ("initial_encoder_sha256", "initial_model_sha256", "initial_rng_sha256",
                    "first64_train_order_sha256", "rows", "runtime", "class_counts_train_only", "updates_per_epoch"):
            m[key] = "same"
        old = dict(m, config=expected)
        with patch("src.distillation.read_json", return_value=old):
            check_reference_initialization(c, 42, m)
            changed = copy.deepcopy(m)
            changed["initial_rng_sha256"] = "different"
            with self.assertRaises(ValueError):
                check_reference_initialization(c, 42, changed)

    def test_mean_gain_without_recall_guard_is_failure(self):
        def score(f1, recall):
            return {"macro_f1": f1, "per_class": [{"recall": r} for r in recall]}
        pairs = [(score(.79, [.9, .55, .8]), score(.78, [.9, .6, .8]))]*3
        result = practical_screen(pairs)
        self.assertTrue(result["checks"]["mean_macro_gain"])
        self.assertFalse(result["checks"]["off_recall"])
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
