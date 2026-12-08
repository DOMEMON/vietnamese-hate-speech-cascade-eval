import unittest
from types import SimpleNamespace

import torch
from torch import nn

from src.model import JournalPAC
from src.train_vicorpreviews import model_fingerprint
from tools.diagnose_native_gradients import (TERMS, accumulate, gradient_vectors, loss_terms,
                                           make_panels, prediction_rows, vector_stats)


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=12)
        self.embedding = nn.Embedding(32, 12)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class GradientProbeTests(unittest.TestCase):
    def test_panels_deterministic_disjoint_and_independent_of_input_order(self):
        rows = [{"row_id": str(i), "group_id": str(i // 2), "main_label": i % 3, "source_split": "train"}
                for i in range(60)]
        spans = torch.tensor([[0, i % 2] for i in range(60)])
        a = make_panels(rows, spans, 10, 131027)
        b = make_panels(list(reversed(rows)), spans.flip(0), 10, 131027)
        self.assertEqual({k: [rows[i]["row_id"] for i in ids] for k, ids in a.items()},
                         {k: [list(reversed(rows))[i]["row_id"] for i in ids] for k, ids in b.items()})
        groups = [{rows[i]["group_id"] for i in ids} for ids in a.values()]
        self.assertFalse(groups[0] & groups[1])
        self.assertEqual([len(g) for g in groups], [10, 10])

    def test_panels_reject_non_train_and_duplicate_ids(self):
        rows = [{"row_id": str(i), "group_id": str(i), "main_label": 0, "source_split": "train"} for i in range(6)]
        rows[0]["source_split"] = "dev"
        with self.assertRaises(ValueError):
            make_panels(rows, torch.zeros(6, 2), 2, 1)
        rows[0]["source_split"] = "train"
        rows[0]["row_id"] = "1"
        with self.assertRaises(ValueError):
            make_panels(rows, torch.zeros(6, 2), 2, 1)

    def test_undefined_cosines_and_coefficient(self):
        vectors = {k: torch.zeros(2) for k in TERMS}
        vectors["main"] = torch.tensor([3.0, 4.0])
        vectors["span_w10"] = torch.tensor([-6.0, -8.0])
        stats = vector_stats(vectors)
        self.assertIsNone(stats["cosines"]["main:span_w1"])
        self.assertAlmostEqual(stats["cosines"]["main:span_w10"], -1.0)
        self.assertAlmostEqual(stats["weighted_span_to_main_norm_ratio"]["main:span_w10"], 0.2)
        self.assertAlmostEqual(stats["span_norms_after_coefficient_0_1"]["span_w10"], 1.0)

    def test_accumulation_uses_vector_mean_not_mean_cosine(self):
        acc = {}
        first = {k: torch.tensor([2.0, 0.0]) for k in TERMS}
        second = {k: torch.tensor([0.0, 4.0]) for k in TERMS}
        accumulate(acc, first, 0.5)
        accumulate(acc, second, 0.5)
        for value in acc.values():
            torch.testing.assert_close(value, torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(first["main"], torch.tensor([2.0, 0.0]))

    def model_and_batch(self):
        cfg = {"dropout": 0.2, "cnn_filters": 4, "cnn_kernels": [1, 2, 3, 5], "gradient_checkpointing": False}
        model = JournalPAC(cfg, "multitask", TinyEncoder()).eval()
        ids = torch.arange(16).reshape(2, 8)
        batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "main_labels": torch.tensor([0, 2]),
                 "span_labels": torch.tensor([[-100, 0, 1, 0, 1, 0, 1, -100], [-100] * 8])}
        return model, batch

    def test_losses_gradients_no_update_eval_rng_and_missing_labels(self):
        model, batch = self.model_and_batch()
        before = model_fingerprint(model)
        rng = torch.get_rng_state().clone()
        first = model(batch["input_ids"], batch["attention_mask"])
        second = model(batch["input_ids"], batch["attention_mask"])
        losses = loss_terms(first, second, batch, torch.tensor([0.5, 1.0, 1.5]))
        self.assertLess(abs(float(losses["rdrop"].detach())), 1e-6)
        vectors, missing = gradient_vectors(losses, list(model.encoder.parameters()))
        self.assertEqual(set(vectors), set(TERMS))
        self.assertTrue(all(torch.isfinite(v).all() for v in vectors.values()))
        self.assertTrue(all(n == 0 for n in missing.values()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(before, model_fingerprint(model))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        predictions = prediction_rows(first, batch, [{"row_id": str(i), "main_label": i * 2} for i in range(2)])
        self.assertEqual(predictions[1]["availability"], "unavailable")
        self.assertIsNone(predictions[1]["predicted_positive_tokens"])

    def test_all_missing_span_labels_have_zero_gradient(self):
        model, batch = self.model_and_batch()
        batch["span_labels"].fill_(-100)
        first = model(batch["input_ids"], batch["attention_mask"])
        losses = loss_terms(first, first, batch, torch.ones(3))
        vectors, _ = gradient_vectors(losses, list(model.encoder.parameters()))
        self.assertEqual(float(vectors["span_w10"].norm()), 0)
        self.assertIsNone(vector_stats(vectors)["cosines"]["main:span_w10"])

    def test_weighted_ce_matches_original_reduction(self):
        model, batch = self.model_and_batch()
        first = model(batch["input_ids"], batch["attention_mask"])
        weights = torch.tensor([0.5, 1.0, 1.5])
        losses = loss_terms(first, first, batch, weights)
        expected = nn.functional.cross_entropy(first["main"], batch["main_labels"], weight=weights)
        torch.testing.assert_close(losses["main_cb"], expected)
        mask = batch["span_labels"].ne(-100)
        expected = nn.functional.cross_entropy(first["spans"][mask], batch["span_labels"][mask], weight=torch.tensor([1., 10.]))
        torch.testing.assert_close(losses["span_w10"], expected)


if __name__ == "__main__":
    unittest.main()
