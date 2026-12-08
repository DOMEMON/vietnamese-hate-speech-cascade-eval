import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.train import read_views
from src.train_full import atomic_save, capture_rng, epoch_batches, restore_rng
from tools.audit_common import ROOT, read_json
from tools.test_assets import requires_research_assets


class FullDevelopmentTests(unittest.TestCase):
    @requires_research_assets
    def test_full_views_are_not_subsampled_and_do_not_overlap(self):
        config = read_json(ROOT / "configs/full_dev_v1.json")
        manifest = read_json(ROOT / config["data_dir"] / "manifest.json")
        views, _, _ = read_views(config)
        for name, rows in views.items():
            self.assertEqual(len(rows), manifest["files"][name]["rows"])
        self.assertEqual(config["seeds"], [42, 2024, 3407])
        self.assertFalse(config["test_evaluation_allowed"])
        train_groups = {r["group_id"] for r in views["train"]}
        for name in ("dev", "targets_dev", "spans_dev"):
            self.assertFalse(train_groups & {r["group_id"] for r in views[name]})

    def test_resumed_batches_preserve_order_without_changing_global_rng(self):
        dataset = TensorDataset(torch.arange(23))
        expected = torch.cat([batch[0] for batch in epoch_batches(dataset, 42, 2, 2)])
        before = torch.get_rng_state().clone()
        resumed = torch.cat([batch[0] for batch in epoch_batches(dataset, 42, 2, 2, start_batch=8)])
        self.assertTrue(torch.equal(expected[16:], resumed))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        other = torch.cat([batch[0] for batch in epoch_batches(dataset, 42, 3, 2)])
        self.assertFalse(torch.equal(expected, other))

    def test_checkpoint_restores_optimizer_scheduler_and_dropout_rng(self):
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.2), nn.Linear(4, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
        inputs = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 12

        def step(network, optim, sched):
            optim.zero_grad(set_to_none=True)
            loss = network(inputs).square().mean()
            loss.backward()
            optim.step()
            sched.step()
            return loss.detach().clone()

        step(model, optimizer, scheduler)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "rng": capture_rng()}, path)
            expected_loss = step(model, optimizer, scheduler)
            expected_random = (random.random(), float(np.random.random()))
            replacement = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.2), nn.Linear(4, 1))
            new_optimizer = torch.optim.AdamW(replacement.parameters(), lr=0.01)
            new_scheduler = torch.optim.lr_scheduler.StepLR(new_optimizer, step_size=1, gamma=0.9)
            state = torch.load(path, weights_only=True)
            replacement.load_state_dict(state["model"])
            new_optimizer.load_state_dict(state["optimizer"])
            new_scheduler.load_state_dict(state["scheduler"])
            restore_rng(state["rng"])
            actual_loss = step(replacement, new_optimizer, new_scheduler)
            self.assertTrue(torch.equal(expected_loss, actual_loss))
            for expected, actual in zip(model.parameters(), replacement.parameters()):
                self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(expected_random, (random.random(), float(np.random.random())))
            self.assertEqual(optimizer.param_groups[0]["lr"], new_optimizer.param_groups[0]["lr"])
            self.assertFalse(path.with_suffix(".pt.tmp").exists())


if __name__ == "__main__":
    unittest.main()
