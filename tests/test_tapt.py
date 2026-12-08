import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from src.tapt import load_inputs, manifest, mask_tokens, transfer_encoder, validate_master
from tools.audit_common import read_json
from tools.run_tapt_v1 import assert_nested_equal


class TaptMaskTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[0, 5, 6, 7, 8, 2, 1, 1], [0, 9, 10, 11, 12, 2, 1, 1]])
        self.attention = self.ids.ne(1).long()

    def mask(self, ids=None, attention=None, rows=None, epoch=1, probability=.15):
        return mask_tokens(self.ids if ids is None else ids,
                           self.attention if attention is None else attention,
                           ['a', 'b'] if rows is None else rows, 42, epoch, 30, [0, 1, 2, 3, 29], 29, probability)

    def test_special_padding_unchanged_and_not_targets(self):
        result, labels = self.mask(probability=1.)
        special = self.ids.eq(0) | self.ids.eq(1) | self.ids.eq(2)
        self.assertTrue(torch.equal(result[special], self.ids[special]))
        self.assertTrue(labels[special].eq(-100).all())
        self.assertTrue(torch.equal(labels[~special], self.ids[~special]))

    def test_zero_probability_still_masks_one_per_example(self):
        _, labels = self.mask(probability=0.)
        self.assertEqual(labels.ne(-100).sum(1).tolist(), [1, 1])

    def test_no_global_rng_consumption(self):
        before = torch.get_rng_state().clone()
        self.mask()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_batch_and_resume_invariant(self):
        batch = self.mask()
        for i, key in enumerate(['a', 'b']):
            single = self.mask(self.ids[i:i+1], self.attention[i:i+1], [key])
            self.assertTrue(torch.equal(batch[0][i], single[0][0]))
            self.assertTrue(torch.equal(batch[1][i], single[1][0]))

    def test_epoch_changes_dynamic_mask(self):
        a = self.mask(epoch=1, probability=1.)[0]
        b = self.mask(epoch=2, probability=1.)[0]
        self.assertFalse(torch.equal(a, b))

    def test_no_text_rejected(self):
        with self.assertRaises(ValueError):
            self.mask(torch.tensor([[0, 2, 1]]), torch.tensor([[1, 1, 0]]), ['empty'])

    def test_inputs_not_modified(self):
        before = self.ids.clone()
        self.mask()
        self.assertTrue(torch.equal(before, self.ids))


class TaptGuardTests(unittest.TestCase):
    def test_mlm_opens_separate_unlabeled_manifest(self):
        root = Path(__file__).resolve().parents[1]
        master = read_json(root / 'configs/tapt_v1.json')
        payload = {'test_loaded': False, 'splits': {'mlm_train': {}}}
        with patch('src.tapt.read_json', return_value=payload) as reader:
            self.assertEqual(manifest(master, 'mlm'), payload)
            self.assertEqual(reader.call_args.args[0].name, 'mlm_bundle.json')

    def test_test_scope_rejected(self):
        root = Path(__file__).resolve().parents[1]
        master = read_json(root / 'configs/tapt_v1.json')
        master['test_evaluation_allowed'] = True
        with self.assertRaises(ValueError):
            validate_master(master)

    def test_mlm_rejects_class_labels_and_never_opens_dev(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / 'data/processed/tapt_v1'
            folder.mkdir(parents=True)
            path = folder / 'mlm_train.pt'
            torch.save({'input_ids': torch.zeros(1, 256, dtype=torch.long),
                        'attention_mask': torch.ones(1, 256, dtype=torch.long),
                        'main_labels': torch.tensor([0])}, path)
            from tools.audit_common import sha256
            bundle = {'splits': {'mlm_train': {'path': str(path.relative_to(root)),
                'sha256': sha256(path), 'rows': [{'row_id': 'vicorpreviews/train:1'}]}}}
            with patch('src.tapt.ROOT', root), patch('src.tapt.manifest', return_value=bundle):
                with self.assertRaisesRegex(ValueError, 'Unexpected tensor fields'):
                    load_inputs({'data_dir': 'data/processed/tapt_v1'}, 'mlm')

    def test_transfer_rejects_missing_encoder_layer(self):
        model = nn.Linear(2, 2)
        with self.assertRaises(ValueError):
            transfer_encoder(model, {'weight': model.weight.detach().clone()})

    def test_transfer_preserves_exact_tensors(self):
        a, b = nn.Linear(2, 2), nn.Linear(2, 2)
        self.assertEqual(transfer_encoder(a, b.state_dict()), [])
        self.assertTrue(torch.equal(a.weight, b.weight))

    def test_recovery_mismatch_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):
            assert_nested_equal({'a': torch.tensor([1])}, {'a': torch.tensor([2])})


if __name__ == '__main__':
    unittest.main()
