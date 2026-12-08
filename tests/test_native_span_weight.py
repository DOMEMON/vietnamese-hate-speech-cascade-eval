import copy
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tools.audit_common import ROOT, read_json
from tools.run_native_span_weight import (PAIR_FIELDS, compare_metadata, compare_results,
                                         recover_budget, require_budget, resolve_recorded_sources,
                                         validate_intervention)


class SpanWeightTests(unittest.TestCase):
    def test_only_positive_weight_may_change(self):
        base = read_json(ROOT / 'experiments/vicorpreviews_native_v1/resolved_configs/ms.json')
        new = dict(base, span_positive_weight_cap=1.0, experiment_id='new')
        validate_intervention(base, new)
        for key, value in [('epochs', 6), ('span_loss_weight', 0.05), ('encoder_lr', 1e-5),
                           ('test_evaluation_allowed', True), ('native_arm', 'm0')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_intervention(base, dict(new, **{key: value}))

    def test_initialization_mismatch_is_rejected(self):
        old = {key: 'same' for key in PAIR_FIELDS}
        old.update(span_positive_weight_train_only=10.0,
                   alignment={'train': {'negative_span_tokens': 200, 'positive_span_tokens': 10}})
        new = dict(old, span_positive_weight_train_only=1.0,
                   target_annotations_available=False, test_loaded=False)
        compare_metadata(old, new)
        for key in PAIR_FIELDS:
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_metadata(old, dict(new, **{key: 'different'}))

    def test_smoke_reference_weight_can_be_below_its_cap(self):
        old = {key: 'same' for key in PAIR_FIELDS}
        old.update(span_positive_weight_train_only=7.9,
                   alignment={'train': {'negative_span_tokens': 79, 'positive_span_tokens': 10}})
        new = dict(old, span_positive_weight_train_only=1.0,
                   target_annotations_available=False, test_loaded=False)
        compare_metadata(old, new)

    def test_cap1_means_unweighted_masked_ce_not_one_tenth_loss(self):
        logits = torch.tensor([[0.2, 0.8], [0.9, 0.1], [1.3, -0.1]], requires_grad=True)
        labels = torch.tensor([1, 0, -100])
        w1 = F.cross_entropy(logits, labels, weight=torch.tensor([1.0, 1.0]))
        w10 = F.cross_entropy(logits, labels, weight=torch.tensor([1.0, 10.0]))
        self.assertTrue(torch.allclose(w1, F.cross_entropy(logits, labels)))
        self.assertFalse(torch.allclose(w1, w10 / 10))
        w1.backward()
        self.assertEqual(float(logits.grad[-1].abs().sum()), 0)

    def values(self, delta=0, hate_delta=0):
        return {'macro_f1': 0.78 + delta, 'offensive_recall': 0.65,
                'hate_recall': 0.8 + hate_delta, 'clean_fpr': 0.08}

    def test_partial_seed_results_cannot_pass_screen(self):
        candidate = {'42': self.values(0.1)}
        baseline = {str(s): self.values() for s in [42, 2024, 3407]}
        result = compare_results(candidate, baseline, [42, 2024, 3407])
        self.assertFalse(result['complete'])
        self.assertEqual(result['paired_seeds'], ['42'])
        self.assertEqual(result['decision'], 'pending_all_three_seeds')

    def test_class_tradeoff_blocks_screen_despite_macro_gain(self):
        baseline = {str(s): self.values() for s in [42, 2024, 3407]}
        candidate = {s: self.values(0.01, -0.02) for s in baseline}
        result = compare_results(candidate, baseline, [42, 2024, 3407])
        self.assertEqual(result['decision'], 'screen_not_met')
        self.assertFalse(result['classification_screen']['hate_recall_guard'])
        candidate = {s: self.values(0.01) for s in baseline}
        self.assertEqual(compare_results(candidate, baseline, [42, 2024, 3407])['decision'], 'screen_pass')

    def test_interruption_budget_is_not_reset(self):
        ledger = {'charged_seconds': 12, 'attempts': [],
                  'active': {'started_unix': 100, 'seconds': 4}}
        recover_budget(ledger, 140)
        self.assertEqual(ledger['charged_seconds'], 52)
        self.assertIsNone(ledger['active'])
        prior = copy.deepcopy(ledger)
        recover_budget(ledger, 150)
        self.assertEqual(prior, ledger)
        with self.assertRaises(RuntimeError):
            require_budget(ledger, 50)

    def test_missing_original_requires_exact_receipted_snapshot(self):
        source = str(ROOT / 'missing_original.csv')
        snapshot = str(ROOT / 'data/raw/test_snapshot.csv')
        hashes = {source: 'ABC', snapshot: 'ABC'}
        receipt = {'files': {'train': {'source': source, 'path': 'data/raw/test_snapshot.csv', 'sha256': 'ABC'}}}
        with patch('pathlib.Path.exists', lambda p: str(p) != source), \
                patch('tools.run_native_span_weight.sha256', return_value='ABC'):
            verified, relocations = resolve_recorded_sources(hashes, receipt)
            self.assertEqual(verified, {snapshot: 'ABC'})
            self.assertIn(source, relocations)
            with self.assertRaises(ValueError):
                resolve_recorded_sources(hashes, {'files': {}})
        with patch('pathlib.Path.exists', lambda p: str(p) != source), \
                patch('tools.run_native_span_weight.sha256', return_value='WRONG'):
            with self.assertRaises(ValueError):
                resolve_recorded_sources(hashes, receipt)


if __name__ == '__main__':
    unittest.main()
