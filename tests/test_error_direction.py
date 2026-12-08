import unittest

import numpy as np

from tools.analyze_error_direction import aligned_probabilities, diagnostic, train_neighbors


class ErrorDirectionTests(unittest.TestCase):
    def test_alignment_rejects_duplicates_and_invalid_probabilities(self):
        rows = [{'row_id': 'a', 'main_label': 0}]
        entry = {'row_id': 'a', 'gold': 0, 'prediction': 0, 'probabilities': [.8, .1, .1]}
        np.testing.assert_allclose(aligned_probabilities([entry], rows), [[.8, .1, .1]])
        for bad in ([entry, entry], [dict(entry, gold=1)], [dict(entry, probabilities=[1, 1, 1])],
                    [dict(entry, probabilities=[float('nan'), 0, 0])], [dict(entry, prediction=2)]):
            with self.assertRaises(ValueError):
                aligned_probabilities(bad, rows)

    def test_partition_and_confident_errors(self):
        gold = np.array([0, 1, 1, 2, 0])
        p = np.array([[.01, .98, .01], [.95, .03, .02], [.1, .1, .8], [.1, .8, .1], [.8, .1, .1]])
        result = diagnostic(gold, p, np.array([1, 1, 1, 1, 0], dtype=bool), list('abcde'))
        self.assertEqual(result['wrong_rows'], 4)
        self.assertEqual(list(result['error_boundaries'].values()), [1, 1, 1, 1])
        self.assertEqual(result['confidence_thresholds']['0.9']['persistent_high_confidence'], 2)

    def test_referral_selection_does_not_use_gold(self):
        p = np.array([[.6, .3, .1]] * 10)
        # Deterministic ID tie break chooses a, which is index 9.
        ids = list('jihgfedcba')
        persistent = np.array([False] * 9 + [True])
        for gold in (np.zeros(10, dtype=int), np.ones(10, dtype=int)):
            result = diagnostic(gold, p, persistent, ids)
            self.assertEqual(result['uncertainty_referral']['0.1']['persistent_referred'], 1)

    def test_neighbors_use_train_candidates_and_exclude_same_group(self):
        def row(i, label, text, group):
            return {'row_id': i, 'main_label': label, 'text': text, 'model_text': text, 'group_id': group}
        train = [row('train:a', 0, 'same work words', 'g'), row('train:b', 0, 'same work terms', 'b'),
                 row('train:c', 1, 'work words different', 'c'), row('train:d', 2, 'other work words', 'd')]
        query = dict(row('dev:a', 1, 'same work words UNIQUEQUERY', 'g'), case_id='case')
        neighbors = train_neighbors(train, [query])
        self.assertEqual(len(neighbors), 3)
        self.assertNotIn('train:a', [r['train_row_id'] for r in neighbors])
        self.assertTrue(all(r['train_row_id'].startswith('train:') for r in neighbors))


if __name__ == '__main__':
    unittest.main()
