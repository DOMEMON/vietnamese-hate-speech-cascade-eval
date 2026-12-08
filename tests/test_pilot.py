import unittest
from types import SimpleNamespace

import torch
from torch import nn
from transformers import AutoTokenizer

from src.alignment import encode_aligned, segmented_to_raw
from src.model import JournalPAC, joint_loss
from src.train import read_views
from tools.audit_common import ROOT, read_json
from tools.test_assets import requires_research_assets


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=12)
        self.embedding = nn.Embedding(32, 12)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class PilotTests(unittest.TestCase):
    def config(self):
        c = read_json(ROOT / "configs/pilot_v1.json")
        c.update({"cnn_filters": 4, "dropout": 0.0, "gradient_checkpointing": False})
        return c

    def test_missing_aux_labels_are_safe_and_heads_receive_gradients(self):
        for variant in ("pac", "multitask", "target_attention"):
            config = self.config()
            model = JournalPAC(config, variant, TinyEncoder())
            ids = torch.arange(16).view(2, 8)
            mask = torch.ones_like(ids)
            first, second = model(ids, mask), model(ids, mask)
            batch = {"main_labels": torch.tensor([0, 2]),
                     "target_labels": torch.full((2, 5), -100), "span_labels": torch.full((2, 8), -100)}
            loss = joint_loss(first, second, batch, config)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertGreater(float(model.classifier.weight.grad.abs().sum()), 0)

    def test_matched_parameters_and_distinct_attention_behavior(self):
        config = self.config()
        torch.manual_seed(7)
        control = JournalPAC(config, "multitask", TinyEncoder())
        candidate = JournalPAC(config, "target_attention", TinyEncoder())
        candidate.load_state_dict(control.state_dict())
        self.assertEqual(sum(p.numel() for p in control.parameters()), sum(p.numel() for p in candidate.parameters()))
        ids, mask = torch.arange(16).view(2, 8), torch.ones(2, 8, dtype=torch.long)
        a, b = control(ids, mask), candidate(ids, mask)
        self.assertEqual(b["targets"].shape, (2, 5, 4))
        self.assertFalse(torch.allclose(a["main"], b["main"]))

    def test_active_auxiliary_supervision_updates_auxiliary_heads(self):
        config = self.config()
        model = JournalPAC(config, "target_attention", TinyEncoder())
        ids, mask = torch.arange(16).view(2, 8), torch.ones(2, 8, dtype=torch.long)
        batch = {"main_labels": torch.tensor([0, 2]), "target_labels": torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 1]]),
                 "span_labels": torch.tensor([[-100, 0, 1, 0, 1, 0, 1, -100]] * 2)}
        loss = joint_loss(model(ids, mask), model(ids, mask), batch, config)
        loss.backward()
        self.assertGreater(float(model.span_head.weight.grad.abs().sum()), 0)
        self.assertTrue(all(float(head.weight.grad.abs().sum()) > 0 for head in model.target_heads))
        self.assertGreater(float(model.queries.weight.grad.abs().sum()), 0)

    def test_alignment_rejects_meaning_changing_transform(self):
        mapping, issue = segmented_to_raw("xin chao", "xin_chao")
        self.assertIsNone(issue)
        self.assertEqual(mapping[0], 0)
        _, issue = segmented_to_raw("khong tot", "tot")
        self.assertEqual(issue, "segmentation_changed_nonspace_characters")

    @requires_research_assets
    def test_real_phobert_token_parity_and_raw_span_projection(self):
        config = self.config()
        tokenizer = AutoTokenizer.from_pretrained(config["model_name"], revision=config["model_revision"],
                                                 local_files_only=True, use_fast=False)
        row = {"row_id": "synthetic", "text": "xin chao", "model_text": "xin_chao",
               "main_label": 0, "target_labels": [-100] * 5, "span_indices": [4, 5, 6, 7]}
        encoded, audit = encode_aligned(row, tokenizer, 16)
        expected = tokenizer(row["model_text"], max_length=16, padding="max_length", truncation=True)
        self.assertEqual(encoded["input_ids"], expected["input_ids"])
        self.assertTrue(audit["token_id_parity"])
        self.assertIsNone(audit["issue"])
        self.assertIn(1, encoded["span_labels"])
        self.assertEqual(encoded["span_labels"][0], -100)
        self.assertEqual(encoded["span_labels"][-1], -100)

    @requires_research_assets
    def test_verified_views_have_no_cross_task_training_overlap(self):
        views, _, _ = read_views(read_json(ROOT / "configs/pilot_v1.json"))
        train = {row["group_id"] for row in views["train"]}
        self.assertTrue(train)
        for name, rows in views.items():
            if name != "train":
                self.assertFalse(train & {row["group_id"] for row in rows})
        self.assertTrue(any(row["target_labels"][0] >= 0 for row in views["train"]))
        self.assertTrue(any(row["span_indices"] for row in views["train"]))


if __name__ == "__main__":
    unittest.main()
