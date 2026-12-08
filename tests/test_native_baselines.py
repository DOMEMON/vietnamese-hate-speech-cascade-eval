import copy
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from src.native_baselines import LinearBaseline, validate_config
from src.model import joint_loss
from tools.audit_common import ROOT, read_json
from tools.run_native_baselines import validate_probabilities
from tools.prepare_native_baselines import input_key, protected_keys


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=6)
        self.embedding = nn.Embedding(20, 6)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class BaselineTests(unittest.TestCase):
    def model(self):
        torch.manual_seed(42)
        return LinearBaseline({'dropout': 0, 'gradient_checkpointing': False}, Encoder())

    def test_padding_does_not_contribute_to_mean(self):
        model = self.model()
        a = model(torch.tensor([[1, 2, 3]]), torch.tensor([[1, 1, 0]]))['main']
        b = model(torch.tensor([[1, 2, 9, 10]]), torch.tensor([[1, 1, 0, 0]]))['main']
        self.assertTrue(torch.allclose(a, b))
        a.sum().backward()
        self.assertEqual(float(model.encoder.embedding.weight.grad[3].abs().sum()), 0)

    def test_loss_has_only_main_task_and_finite_gradient(self):
        model = self.model()
        out = model(torch.tensor([[1, 2], [3, 4]]), torch.ones(2, 2, dtype=torch.long))
        self.assertEqual(set(out), {'main'})
        loss = joint_loss(out, out, {'main_labels': torch.tensor([0, 2])}, {'rdrop_alpha': 1.0})
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.encoder.embedding.weight.grad.abs().sum()), 0)

    def test_state_reload_reproduces_logits(self):
        model = self.model()
        ids, mask = torch.tensor([[1, 2]]), torch.ones(1, 2, dtype=torch.long)
        state = copy.deepcopy(model.state_dict())
        expected = model(ids, mask)['main']
        with torch.no_grad():
            model.classifier.weight.add_(1)
        model.load_state_dict(state)
        self.assertTrue(torch.equal(expected, model(ids, mask)['main']))

    def test_baseline_rejects_recipe_or_test_change(self):
        config = read_json(ROOT / 'experiments/native_baselines_v1/resolved_configs/phobert_linear.json')
        validate_config(config)
        for key, value in [('test_evaluation_allowed', True), ('span_loss_weight', 0.1),
                           ('model_revision', 'main'), ('encoder_lr', 1e-4), ('seeds', [42])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(dict(config, **{key: value}))

    def test_probability_validation_rejects_nan_and_wrong_argmax(self):
        validate_probabilities([{'probabilities': [0.1, 0.2, 0.7], 'prediction': 2}])
        for p, pred in [([float('nan'), 0, 1], 2), ([0.1, 0.2, 0.7], 1), ([1, 1, 1], 0)]:
            with self.assertRaises(ValueError):
                validate_probabilities([{'probabilities': p, 'prediction': pred}])

    def test_token_input_key_is_order_sensitive(self):
        self.assertNotEqual(input_key([1, 2]), input_key([2, 1]))
        self.assertEqual(input_key([1, 2]), input_key([1, 2]))


if __name__ == '__main__':
    unittest.main()
