import unittest
from types import SimpleNamespace

import torch
from torch import nn

from src.model import JournalPAC, joint_loss
from src.train_vicorpreviews import model_fingerprint
from src.vicorpreviews_metrics import prepare_projection
from tools.test_assets import requires_research_assets


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=12)
        self.embedding = nn.Embedding(32, 12)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class NativeTrainingTests(unittest.TestCase):
    def config(self, span_weight):
        return {"dropout": 0.0, "cnn_filters": 4, "cnn_kernels": [1, 2, 3, 5],
                "gradient_checkpointing": False, "rdrop_alpha": 1.0,
                "target_loss_weight": 0.0, "span_loss_weight": span_weight}

    def model(self, span_weight):
        torch.manual_seed(42)
        return JournalPAC(self.config(span_weight), "multitask", TinyEncoder())

    def test_span_loss_is_only_training_difference_and_no_targets_are_invented(self):
        m0, ms = self.model(0), self.model(0.1)
        self.assertEqual(model_fingerprint(m0), model_fingerprint(ms))
        ids = torch.arange(16).view(2, 8)
        mask = torch.ones_like(ids)
        batch = {"main_labels": torch.tensor([0, 2]), "target_labels": torch.full((2, 5), -100),
                 "span_labels": torch.tensor([[-100, 0, 1, 0, 1, 0, 1, -100], [-100] * 8])}
        outputs0, outputs1 = m0(ids, mask), ms(ids, mask)
        self.assertTrue(torch.equal(outputs0["main"], outputs1["main"]))
        loss0 = joint_loss(outputs0, outputs0, batch, self.config(0))
        loss1 = joint_loss(outputs1, outputs1, batch, self.config(0.1))
        self.assertGreater(float(loss1.detach()), float(loss0.detach()))
        loss0.backward()
        loss1.backward()
        self.assertEqual(float(m0.span_head.weight.grad.abs().sum()), 0)
        self.assertGreater(float(ms.span_head.weight.grad.abs().sum()), 0)
        self.assertTrue(all(float(h.weight.grad.abs().sum()) == 0 for h in ms.target_heads))

    def test_parameter_fingerprint_does_not_change_rng(self):
        model = self.model(0)
        before = torch.get_rng_state().clone()
        first = model_fingerprint(model)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(first, model_fingerprint(model))
        with torch.no_grad():
            model.classifier.weight[0, 0] += 1
        self.assertNotEqual(first, model_fingerprint(model))

    @requires_research_assets
    def test_known_raw_gold_survives_segmentation_failure(self):
        from transformers import AutoTokenizer
        from tools.audit_common import ROOT, read_json
        cfg = read_json(ROOT / "configs/full_dev_v1.json")
        tok = AutoTokenizer.from_pretrained(cfg["model_name"], revision=cfg["model_revision"], local_files_only=True, use_fast=False)
        row = {"source_split": "dev", "text": "bad", "model_text": "good",
               "span_diagnostic": {"safe_unique_projection": True}, "raw_span_intervals": [[0, 3]], "span_indices": None}
        projection = prepare_projection(row, tok, 256)
        self.assertTrue(projection["gold_available"])
        self.assertEqual(projection["gold_raw_indices"], [0, 1, 2])
        self.assertIsNotNone(projection["projection_issue"])
        row["span_diagnostic"]["safe_unique_projection"] = False
        row["raw_span_intervals"] = None
        self.assertIsNone(prepare_projection(row, tok, 256)["gold_raw_indices"])
        row["source_split"] = "test"
        with self.assertRaises(ValueError):
            prepare_projection(row, tok, 256)


if __name__ == "__main__":
    unittest.main()
