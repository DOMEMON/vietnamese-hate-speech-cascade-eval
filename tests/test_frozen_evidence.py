import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.frozen_evidence import ARMS, FEATURE_KEYS, design, fit_head, normalization, permutation_indices, replay_head, representations, text_mask
from tools.audit_common import ROOT, sha256, write_json
from tools.run_frozen_evidence_probe import cached_features, root_config


class FrozenEvidenceTests(unittest.TestCase):
    def test_padding_specials_and_empty_fallback(self):
        hidden = torch.tensor([[[10.], [1.], [3.], [20.], [99.]], [[2.], [4.], [90.], [90.], [90.]]], requires_grad=True)
        ids = torch.tensor([[0, 4, 5, 2, 1], [0, 2, 1, 1, 1]])
        mask = ids.ne(1)
        logits = torch.zeros(2, 5, 2)
        values = representations(hidden, logits, ids, mask, ['a', 'b'], 42, 241024, [0, 2, 1])
        self.assertEqual(values['global'][0].item(), 8.5)
        for arm in ARMS:
            self.assertEqual(values[arm][0].item(), 2)
            self.assertEqual(values[arm][1].item(), 3)
            self.assertFalse(values[arm].requires_grad)
        self.assertIsNone(hidden.grad)

    def test_shuffling_preserves_mass_and_is_batch_independent_without_global_rng(self):
        mask = torch.tensor([[0, 1, 1, 1, 0], [0, 1, 1, 0, 0]], dtype=torch.bool)
        state = torch.get_rng_state().clone()
        indices = permutation_indices(mask, ['a', 'b'], 42, 241024)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(indices[1], permutation_indices(mask[1:], ['b'], 42, 241024)[0]))
        self.assertFalse(torch.equal(indices[0], torch.arange(5)))
        w = torch.tensor([[0., .1, .3, .8, 0.], [0., .2, .9, 0., 0.]])
        permuted = w.gather(1, indices)
        self.assertTrue(torch.equal(w.sort(1).values, permuted.sort(1).values))
        self.assertTrue(torch.equal(permuted[~mask], w[~mask]))

    def test_predicted_positions_change_pooling_and_unk_remains_valid(self):
        ids = torch.tensor([[0, 3, 8, 2]])
        mask = torch.ones_like(ids)
        self.assertTrue(text_mask(ids, mask, [0, 2, 1])[0, 1])
        hidden = torch.tensor([[[50.], [1.], [9.], [50.]]])
        logits = torch.tensor([[[0., 0.], [0., -10.], [-10., 0.], [0., 0.]]])
        values = representations(hidden, logits, ids, mask, ['a'], 42, 241024, [0, 2, 1])
        self.assertGreater(values['evidence'].item(), 8.9)
        self.assertLess(values['shuffled'].item(), 1.1)

    def test_train_normalization_shared_across_blocks_and_constant_safe(self):
        train = np.array([[0., 7.], [2., 7.]])
        mean, scale = normalization(train)
        np.testing.assert_array_equal(mean, [1., 7.])
        np.testing.assert_array_equal(scale, [1., 1.])
        f = {'global': np.array([[100., 7.]]), **{a: np.array([[200., 7.]]) for a in ARMS}}
        np.testing.assert_array_equal(design(f, 'evidence', mean, scale), [[99., 0., 199., 0.]])

    def test_logistic_replay_and_same_design_reproduce(self):
        rng = np.random.default_rng(42)
        global_x = rng.normal(size=(36, 4))
        f = {'global': global_x, **{a: global_x.copy() for a in ARMS}}
        mean, scale = normalization(global_x)
        labels = np.arange(36) % 3
        c = root_config()['logistic']
        x = design(f, 'uniform', mean, scale)
        model, p, warning = fit_head(x, labels, x, c)
        self.assertFalse(warning)
        np.testing.assert_allclose(replay_head(f, 'uniform', model.coef_, model.intercept_, mean, scale), p, atol=1e-12)
        other, q, _ = fit_head(design(f, 'shuffled', mean, scale), labels, x, c)
        np.testing.assert_array_equal(p, q)
        self.assertEqual(model.coef_.size + model.intercept_.size, other.coef_.size + other.intercept_.size)

    def test_cached_features_reject_corruption_and_incomplete_extraction(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as directory:
            folder = Path(directory).resolve()
            self.assertTrue(folder.is_relative_to((ROOT / 'tests').resolve()))
            ident = {'hidden_size': 4}
            file = folder / 'chunk_000000.pt'
            block = {k: torch.zeros(2, 3 if k == 'native_probs' else 4) for k in FEATURE_KEYS}
            torch.save(block, file)
            m = {'identity': ident, 'split': 'dev', 'rows': 2, 'complete': True,
                 'chunks': [{'start': 0, 'end': 2, 'file': file.name, 'sha256': sha256(file)}]}
            write_json(folder / 'manifest.json', m)
            self.assertEqual(cached_features(folder, ident, 'dev', 2)['global'].shape, (2, 4))
            m['complete'] = False
            write_json(folder / 'manifest.json', m)
            with self.assertRaises(ValueError):
                cached_features(folder, ident, 'dev', 2)
            m['complete'] = True
            write_json(folder / 'manifest.json', m)
            torch.save({k: value + 1 for k, value in block.items()}, file)
            with self.assertRaises(ValueError):
                cached_features(folder, ident, 'dev', 2)


if __name__ == '__main__':
    unittest.main()
