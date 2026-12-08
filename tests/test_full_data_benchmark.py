import copy
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from src.full_data_benchmark import (ARMS, build_model, class_weights, group_counts,
    master_config, objective, resolved, run_folder)


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.config = SimpleNamespace(hidden_size=8)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class BenchmarkTests(unittest.TestCase):
    def test_scope_and_effective_batch(self):
        c = master_config()
        self.assertEqual(len(c['arms']) * len(c['seeds']), 9)
        for arm in ARMS:
            b = resolved(c, arm)
            self.assertEqual(b['batch_size'] * b['grad_accum'], 16)
            self.assertEqual(b['epochs'], 5)
            self.assertEqual(b['drw_start_epoch'], 4)
            self.assertFalse(b['test_evaluation_allowed'])
            self.assertEqual(resolved(c, arm, True)['drw_start_epoch'], 1)

    def test_identity_scope(self):
        c = master_config()
        with self.assertRaises(ValueError):
            run_folder(c, 'bad', 42)
        with self.assertRaises(ValueError):
            run_folder(c, ARMS[0], 42, False, 'recovery')

    def test_private_head_rng_and_pac_graph(self):
        base = resolved(master_config(), ARMS[0])
        base.update(gradient_checkpointing=False, dropout=0.)
        encoder = TinyEncoder()
        before = torch.get_rng_state().clone()
        a = build_model(base, 'phobert_linear', 42, copy.deepcopy(encoder))
        b = build_model(base, 'phobert_pac', 42, copy.deepcopy(encoder))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertFalse(hasattr(b, 'span_head'))
        self.assertFalse(hasattr(b, 'queries'))
        self.assertEqual(b.cnn.kernels, [1, 2, 3, 5])
        x, mask = torch.tensor([[1, 2, 3, 4, 5, 0]]), torch.tensor([[1, 1, 1, 1, 1, 0]])
        for model in (a, b):
            logits = model(x, mask)['main']
            self.assertEqual(logits.shape, (1, 3))
            logits.sum().backward()
            self.assertTrue(torch.isfinite(model.encoder.embedding.weight.grad).all())

    def test_masked_padding_invariance(self):
        base = resolved(master_config(), ARMS[0])
        base.update(gradient_checkpointing=False, dropout=0.)
        for arm in ARMS[:2]:
            model = build_model(base, arm, 42, TinyEncoder()).eval()
            x = torch.tensor([[1, 2, 3, 4, 5, 0, 0]])
            mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0]])
            a = model(x, mask)['main']
            x[0, -2:] = 12
            self.assertTrue(torch.equal(a, model(x, mask)['main']))

    def check_objective(self, weighted, micro):
        torch.manual_seed(42)
        gold = torch.tensor([0, 0, 1, 2, 0])
        weights = torch.tensor([.2, 1.2, 1.6]) if weighted else None
        first, second = torch.randn(5, 3, requires_grad=True), torch.randn(5, 3, requires_grad=True)
        total = float(weights[gold].sum()) if weighted else 5.
        full = objective({'main': first}, {'main': second}, gold, weights, total, 5)
        full.backward()
        a, b = first.detach().clone().requires_grad_(), second.detach().clone().requires_grad_()
        for i in range(0, 5, micro):
            objective({'main': a[i:i+micro]}, {'main': b[i:i+micro]}, gold[i:i+micro], weights, total, 5).backward()
        self.assertTrue(torch.allclose(first.grad, a.grad, atol=1e-7))
        self.assertTrue(torch.allclose(second.grad, b.grad, atol=1e-7))

    def test_weighted_microbatch_one_matches_group(self):
        self.check_objective(True, 1)

    def test_weighted_uneven_microbatch_matches_group(self):
        self.check_objective(True, 2)

    def test_unweighted_matches_group(self):
        self.check_objective(False, 2)

    def test_group_denominator_and_short_final_group(self):
        gold = torch.tensor([0, 1, 2, 0, 1])
        w = torch.tensor([.2, 1.2, 1.6])
        total, n = group_counts(gold, list(range(5)), 1, 2, 2, w)
        self.assertEqual(n, 4)
        self.assertAlmostEqual(total, 3.2, places=6)
        total, n = group_counts(gold, list(range(5)), 2, 2, 2, w)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(total, 1.2, places=6)

    def test_drw_boundary_uses_train_counts(self):
        b = resolved(master_config(), ARMS[0])
        counts = torch.tensor([10326., 3331., 3256.])
        self.assertIsNone(class_weights(b, counts, 3, 'cpu'))
        w = class_weights(b, counts, 4, 'cpu')
        self.assertAlmostEqual(float(w.mean()), 1., places=6)
        self.assertLess(float(w[0]), float(w[1]))


if __name__ == '__main__':
    unittest.main()
