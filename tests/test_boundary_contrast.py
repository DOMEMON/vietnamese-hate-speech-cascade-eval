import copy
import unittest

import torch
from torch import nn

from src.boundary_contrast import TrainQueue, ema_update, input_groups
from src.train import Tensors


class BoundaryContrastTests(unittest.TestCase):
    def setUp(self):
        self.labels = torch.tensor([0, 1, 2, 1, 0])
        self.groups = torch.tensor([0, 1, 2, 3, 4])
        self.queue = TrainQueue(4, 2, self.labels, self.groups, torch.ones(5, dtype=torch.bool))
        self.config = {'queue_warmup': 2, 'negative_count': 2, 'temperature': .07}
        self.head = nn.Linear(2, 3).requires_grad_(False)

    def test_queue_rejects_nontraining_ids_and_label_mismatch(self):
        for indices, labels in ((torch.tensor([-1]), torch.tensor([0])), (torch.tensor([5]), torch.tensor([0])),
                                (torch.tensor([0]), torch.tensor([2]))):
            with self.assertRaises(ValueError):
                self.queue.enqueue(torch.ones(1, 2), indices, labels)

    def test_ring_retains_only_latest_train_rows_and_detaches(self):
        self.queue.enqueue(torch.randn(5, 2, requires_grad=True), torch.arange(5), self.labels)
        self.assertEqual(int(self.queue.filled), 4)
        self.assertEqual(self.queue.indices.tolist(), [4, 1, 2, 3])
        self.assertFalse(self.queue.features.requires_grad)

    def test_no_same_class_or_group_negative_and_singleton_safe(self):
        self.queue.train_groups[2] = 0
        self.queue.train_reliable[3] = False
        self.queue.enqueue(torch.ones(4, 2), torch.arange(4), self.labels[:4])
        query = torch.tensor([[1., 0.]], requires_grad=True)
        value, stats = self.queue.loss(query, query, query.detach(), self.labels[:1], torch.tensor([0]),
                                       self.head, self.config, 'r2', torch.Generator().manual_seed(3))
        self.assertEqual(stats, {'anchors': 1, 'negatives': 1})
        self.assertTrue(torch.isfinite(value))
        value.backward()
        self.assertIsNotNone(query.grad)
        self.assertTrue(all(p.grad is None for p in self.head.parameters()))

    def test_empty_and_warmup_loss_is_differentiable_zero(self):
        query = torch.ones(1, 2, requires_grad=True)
        value, stats = self.queue.loss(query, query, query, self.labels[:1], torch.tensor([0]),
                                       self.head, self.config, 'r0', torch.Generator())
        value.backward()
        self.assertEqual(value.item(), 0)
        self.assertEqual(stats['anchors'], 0)
        self.assertEqual(query.grad.abs().sum().item(), 0)

    def test_sampling_does_not_change_global_rng_and_state_replays(self):
        self.queue.enqueue(torch.randn(4, 2), torch.arange(4), self.labels[:4])
        gen = torch.Generator().manual_seed(91)
        state = gen.get_state()
        global_state = torch.get_rng_state()
        query = torch.ones(1, 2, requires_grad=True)
        def call():
            return self.queue.loss(query, query, query, self.labels[:1], torch.tensor([0]),
                                   self.head, self.config, 'r1', gen)[0]
        first = call()
        gen.set_state(state)
        second = call()
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(global_state, torch.get_rng_state()))

    def test_ema_and_queue_checkpoint(self):
        online = nn.Linear(2, 3)
        teacher = copy.deepcopy(online).requires_grad_(False)
        with torch.no_grad():
            online.weight.add_(1)
        before = teacher.weight.clone()
        ema_update(online, teacher, .5)
        torch.testing.assert_close(teacher.weight, before + .5)
        self.queue.enqueue(torch.ones(2, 2), torch.tensor([0, 1]), self.labels[:2])
        other = TrainQueue(4, 2, self.labels, self.groups, torch.ones(5, dtype=torch.bool))
        other.load_state_dict(self.queue.state_dict())
        self.assertTrue(all(torch.equal(v, other.state_dict()[k]) for k, v in self.queue.state_dict().items()))

    def test_input_collision_cross_split_rejected(self):
        views = {'train': [{'group_id': 'a', 'main_label': 0}], 'dev': [{'group_id': 'b', 'main_label': 0}]}
        data = {s: Tensors({'input_ids': torch.tensor([[0, 3, 2]]), 'attention_mask': torch.ones(1, 3).long()}) for s in views}
        with self.assertRaises(ValueError):
            input_groups(views, data)

    def test_native_conflicting_input_group_is_not_relabelled(self):
        views = {'train': [{'group_id': 'a', 'main_label': 0}, {'group_id': 'b', 'main_label': 1}],
                 'dev': [{'group_id': 'c', 'main_label': 0}]}
        data = {'train': Tensors({'input_ids': torch.tensor([[0, 3, 2], [0, 3, 2]]), 'attention_mask': torch.ones(2, 3).long()}),
                'dev': Tensors({'input_ids': torch.tensor([[0, 4, 2]]), 'attention_mask': torch.ones(1, 3).long()})}
        groups, reliable = input_groups(views, data)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(reliable, [False, False])
        self.assertEqual([r['main_label'] for r in views['train']], [0, 1])

    def test_hard_negative_selects_highest_weighted_cosine(self):
        self.queue.enqueue(torch.tensor([[1., 0.], [.9, .1], [0., 1.], [-1., 0.]]),
                           torch.arange(4), self.labels[:4])
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
        query = torch.tensor([[1., 0.]], requires_grad=True)
        config = dict(self.config, negative_count=1, temperature=1.)
        value, stats = self.queue.loss(query, query, query.detach(), self.labels[:1], torch.tensor([0]),
                                       self.head, config, 'r2', torch.Generator().manual_seed(4))
        expected = torch.logsumexp(torch.tensor([1., .9 / (.9**2 + .1**2)**.5]), 0) - 1
        torch.testing.assert_close(value, expected)
        self.assertEqual(stats['negatives'], 1)

    def test_no_eligible_negatives_produces_zero_not_nan(self):
        self.queue.train_reliable.fill_(False)
        self.queue.enqueue(torch.ones(4, 2), torch.arange(4), self.labels[:4])
        query = torch.ones(1, 2, requires_grad=True)
        value, stats = self.queue.loss(query, query, query, self.labels[:1], torch.tensor([0]),
                                       self.head, self.config, 'r2', torch.Generator())
        value.backward()
        self.assertEqual(value.item(), 0)
        self.assertEqual(stats['negatives'], 0)


if __name__ == '__main__':
    unittest.main()
