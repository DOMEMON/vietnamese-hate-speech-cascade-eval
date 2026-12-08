import copy
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from src.linear_span import LinearSpan, REFERENCE, joint_loss, validate_config
from src.model import joint_loss as main_loss, masked_ce
from tools.audit_common import ROOT, read_json
from tools.run_aux_ablation import effective_config
from tools.run_linear_span import PAIR_FIELDS, compare_pair, metadata_mismatches


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=6)
        self.embedding = nn.Embedding(20, 6)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def config(arm='l0'):
    return dict(read_json(ROOT / REFERENCE), linear_span_arm=arm,
                reference_config=REFERENCE, variants=['mean_span'],
                span_loss_weight=0.0 if arm == 'l0' else 0.1)


class LinearSpanTests(unittest.TestCase):
    def model(self, arm='l0'):
        torch.manual_seed(42)
        return LinearSpan(dict(config(arm), dropout=0, gradient_checkpointing=False), Encoder())

    def batch(self):
        return {'input_ids': torch.tensor([[1, 2, 3], [4, 5, 6]]),
                'attention_mask': torch.tensor([[1, 1, 0], [1, 1, 1]]),
                'main_labels': torch.tensor([0, 2]),
                'span_labels': torch.tensor([[0, 1, -100], [-100, 0, 1]])}

    def test_paired_models_have_identical_initial_state(self):
        left, right = self.model(), self.model('ls')
        self.assertEqual(left.state_dict().keys(), right.state_dict().keys())
        for key, value in left.state_dict().items():
            self.assertTrue(torch.equal(value, right.state_dict()[key]), key)

    def test_zero_span_weight_matches_main_loss_and_encoder_gradient(self):
        left, right, batch = self.model(), self.model(), self.batch()
        a = left(batch['input_ids'], batch['attention_mask'])
        b = right(batch['input_ids'], batch['attention_mask'])
        weights = torch.tensor([0.5, 2.0, 1.0])
        expected = main_loss({'main': a['main']}, {'main': a['main']}, batch, config(), weights)
        actual = joint_loss(b, b, batch, config(), weights, torch.tensor([1., 10.]))
        self.assertTrue(torch.equal(actual, expected))
        expected.backward()
        actual.backward()
        self.assertTrue(torch.equal(left.encoder.embedding.weight.grad, right.encoder.embedding.weight.grad))
        self.assertEqual(right.span_head.weight.grad.abs().sum().item(), 0)

    def test_span_supervision_changes_encoder_and_span_gradients(self):
        left, right, batch = self.model(), self.model('ls'), self.batch()
        a = left(batch['input_ids'], batch['attention_mask'])
        b = right(batch['input_ids'], batch['attention_mask'])
        joint_loss(a, a, batch, config()).backward()
        joint_loss(b, b, batch, config('ls')).backward()
        self.assertGreater(right.span_head.weight.grad.abs().sum().item(), 0)
        self.assertFalse(torch.equal(left.encoder.embedding.weight.grad, right.encoder.embedding.weight.grad))
        self.assertTrue(torch.isfinite(right.encoder.embedding.weight.grad).all())

    def test_two_forward_span_loss_matches_weighted_reference(self):
        torch.manual_seed(1709)
        batch = self.batch()
        a = {'main': torch.randn(2, 3), 'spans': torch.randn(2, 3, 2)}
        b = {'main': torch.randn(2, 3), 'spans': torch.randn(2, 3, 2)}
        weights = torch.tensor([1., 10.])
        expected = main_loss(a, b, batch, config('ls')) + 0.05 * (
            masked_ce(a['spans'], batch['span_labels'], weights)
            + masked_ce(b['spans'], batch['span_labels'], weights))
        self.assertTrue(torch.allclose(joint_loss(a, b, batch, config('ls'), span_weights=weights), expected))

    def test_unknown_span_positions_do_not_affect_loss(self):
        model, batch = self.model('ls'), self.batch()
        out = model(batch['input_ids'], batch['attention_mask'])
        changed = {key: value.clone() for key, value in out.items()}
        changed['spans'][batch['span_labels'].eq(-100)] = 999
        self.assertTrue(torch.equal(joint_loss(out, out, batch, config('ls')),
                                    joint_loss(changed, changed, batch, config('ls'))))

    def test_entirely_unknown_spans_give_finite_zero_auxiliary_loss(self):
        model, batch = self.model('ls'), self.batch()
        batch['span_labels'].fill_(-100)
        out = model(batch['input_ids'], batch['attention_mask'])
        value = joint_loss(out, out, batch, config('ls'))
        self.assertTrue(torch.equal(value, main_loss(out, out, batch, config('ls'))))
        value.backward()
        self.assertEqual(model.span_head.weight.grad.abs().sum().item(), 0)

    def test_padding_and_span_logits_do_not_change_main_prediction(self):
        model = self.model()
        a = model(torch.tensor([[1, 2, 3]]), torch.tensor([[1, 1, 0]]))['main']
        with torch.no_grad():
            model.span_head.weight.fill_(100)
            model.span_head.bias.fill_(-100)
        b = model(torch.tensor([[1, 2, 9, 10]]), torch.tensor([[1, 1, 0, 0]]))['main']
        self.assertTrue(torch.equal(a, b))

    def test_full_and_smoke_configs_are_accepted(self):
        for arm in ('l0', 'ls'):
            validate_config(config(arm))
            validate_config(effective_config(config(arm), True))

    def test_config_rejects_recipe_and_test_changes(self):
        for key, value in [('test_evaluation_allowed', True), ('span_loss_weight', 0.2),
                           ('model_revision', 'main'), ('encoder_lr', 1e-4), ('seeds', [42]),
                           ('span_positive_weight_cap', 1), ('data_dir', 'other'),
                           ('target_loss_weight', 0.2), ('epochs', 10), ('variants', ['multitask'])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(dict(config(), **{key: value}))

    def test_pair_validation_rejects_initial_state_and_recipe_changes(self):
        left = {key: 'same' for key in PAIR_FIELDS}
        right = copy.deepcopy(left)
        left['config'], right['config'] = config(), config('ls')
        compare_pair(left, right)
        right['initial_model_state_sha256'] = 'different'
        with self.assertRaises(ValueError):
            compare_pair(left, right)
        right['initial_model_state_sha256'] = left['initial_model_state_sha256']
        right['config']['batch_size'] = 100
        with self.assertRaises(ValueError):
            compare_pair(left, right)

    def test_saved_metadata_normalizes_integer_class_keys_only(self):
        actual = {'alignment': {'main_counts': {'0': 15, '1': 5, '2': 4}}, 'seed': 42}
        expected = {'alignment': {'main_counts': {0: 15, 1: 5, 2: 4}}, 'seed': 42}
        self.assertEqual(metadata_mismatches(actual, expected), [])
        wrong_count = copy.deepcopy(actual)
        wrong_count['alignment']['main_counts']['0'] = 14
        self.assertEqual(metadata_mismatches(wrong_count, expected), ['alignment'])
        wrong_seed = dict(actual, seed='42')
        self.assertEqual(metadata_mismatches(wrong_seed, expected), ['seed'])


if __name__ == '__main__':
    unittest.main()
