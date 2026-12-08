"""Native three-class, LAHN-style queue experiment, not an upstream reproduction."""
from __future__ import annotations

from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from .native_baselines import LinearBaseline
from .train import Tensors
from .vicorpreviews_data import read_native_views, load_native_tensors
from tools.audit_common import ROOT, read_json
from tools.prepare_vicorpreviews_v1 import Groups

MASTER = ROOT / 'configs/boundary_contrast_v1.json'
ARMS = ('r0', 'r1', 'r2')


def effective_config(master, smoke=False):
    config = dict(read_json(ROOT / master['reference_config']))
    config.update(target_loss_weight=0.0, span_loss_weight=0.0, min_free_gpu_gib=5.0,
                  min_free_disk_gib=35.0, checkpoint_every_updates=100, progress_every_updates=10)
    if smoke:
        config.update(train_limit=master['smoke_train_rows'], dev_limit=master['smoke_dev_rows'],
                      epochs=1, checkpoint_every_updates=9, progress_every_updates=1)
    return config


def input_groups(views, datasets):
    groups, seen = Groups(), {}
    for split, rows in views.items():
        values = datasets[split].values
        for row, ids, mask in zip(rows, values['input_ids'], values['attention_mask']):
            key = tuple(ids[mask.bool()].tolist())
            groups.union(row['group_id'], seen.setdefault(key, row['group_id']))
    mapped = {s: [groups.find(r['group_id']) for r in rows] for s, rows in views.items()}
    if set(mapped['train']) & set(mapped['dev']):
        raise ValueError('Identical model inputs or duplicate groups cross train/dev')
    labels = defaultdict(set)
    for group, row in zip(mapped['train'], views['train']):
        labels[group].add(row['main_label'])
    lookup = {g: i for i, g in enumerate(sorted(set(mapped['train'])))}
    return ([lookup[g] for g in mapped['train']],
            [len(labels[g]) == 1 for g in mapped['train']])


def load_data(master, smoke=False):
    config = effective_config(master, smoke)
    native = dict(read_json(ROOT / master['reference_config']),
                  train_limit=config['train_limit'], dev_limit=config['dev_limit'])
    views, fingerprints, _ = read_native_views(native)
    datasets, audits = load_native_tensors(views, fingerprints, native)
    group_ids, reliable = input_groups(views, datasets)
    for split in ('train', 'dev'):
        values = {k: v for k, v in datasets[split].values.items()
                  if k in ('input_ids', 'attention_mask', 'main_labels')}
        if split == 'train':
            values['train_index'] = torch.arange(len(views[split]))
        datasets[split] = Tensors(values)
    audits['contrastive_group_policy'] = {
        'train_groups': len(set(group_ids)), 'conflicting_train_rows_excluded_from_contrast_only': reliable.count(False),
        'no_cross_split_model_inputs': True, 'span_target_labels_used_for_training': False}
    return views, fingerprints, datasets, audits, torch.tensor(group_ids), torch.tensor(reliable)


class BoundaryEncoder(LinearBaseline):
    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return {'main': self.classifier(self.dropout(pooled)), 'pooled': pooled}


@torch.no_grad()
def ema_update(online, teacher, momentum):
    source, target = dict(online.named_parameters()), dict(teacher.named_parameters())
    if source.keys() != target.keys():
        raise ValueError('EMA parameter graph mismatch')
    for name, parameter in target.items():
        if parameter.requires_grad:
            raise ValueError('Teacher must not receive gradients')
        parameter.mul_(momentum).add_(source[name], alpha=1 - momentum)


class TrainQueue(nn.Module):
    def __init__(self, size, width, labels, groups, reliable):
        super().__init__()
        self.register_buffer('train_labels', labels.long().clone())
        self.register_buffer('train_groups', groups.long().clone())
        self.register_buffer('train_reliable', reliable.bool().clone())
        self.register_buffer('features', torch.zeros(size, width))
        self.register_buffer('indices', torch.full((size,), -1, dtype=torch.long))
        self.register_buffer('pointer', torch.zeros((), dtype=torch.long))
        self.register_buffer('filled', torch.zeros((), dtype=torch.long))

    def verify_indices(self, indices, labels):
        if (indices.ndim != 1 or indices.dtype != torch.long or indices.numel() != labels.numel()
                or (indices < 0).any() or (indices >= len(self.train_labels)).any()
                or not torch.equal(self.train_labels[indices], labels)):
            raise ValueError('Queue accepts only the declared training identities and labels')

    @torch.no_grad()
    def enqueue(self, features, indices, labels):
        self.verify_indices(indices, labels)
        if features.shape != (len(indices), self.features.shape[1]) or not torch.isfinite(features).all():
            raise ValueError('Invalid training features')
        for feature, index in zip(features, indices):
            position = int(self.pointer)
            self.features[position].copy_(feature.detach().float())
            self.indices[position] = index
            self.pointer.fill_((position + 1) % len(self.indices))
            self.filled.fill_(min(int(self.filled) + 1, len(self.indices)))

    def loss(self, first, second, positive, labels, indices, teacher_classifier, config, mode, generator):
        self.verify_indices(indices, labels)
        if mode not in ARMS:
            raise ValueError('Unknown contrastive arm')
        n = int(self.filled)
        # Dedicated CPU randomness: negative sampling cannot alter dropout RNG.
        random_scores = torch.rand((len(indices), n), generator=generator).to(first.device)
        if n < config['queue_warmup']:
            return (first.float().sum() + second.float().sum()) * 0, {'anchors': 0, 'negatives': 0}
        queued = self.indices[:n]
        raw = self.features[:n].detach()
        keys = F.normalize(raw, dim=-1)
        query = F.normalize(first.float(), dim=-1)
        query2 = F.normalize(second.float(), dim=-1)
        positive = F.normalize(positive.detach().float(), dim=-1)
        with torch.no_grad():
            probability = F.linear(raw, teacher_classifier.weight.float(), teacher_classifier.bias.float()).softmax(-1)
            score = (query.detach() @ keys.T) * probability[:, labels].T
            valid = ((self.train_labels[queued][None] != labels[:, None])
                     & (self.train_groups[queued][None] != self.train_groups[indices][:, None])
                     & self.train_reliable[queued][None] & self.train_reliable[indices][:, None])
            if mode != 'r2':
                score = random_scores
        losses, used, negative_count = [], 0, 0
        for i in range(len(indices)):
            eligible = valid[i].nonzero().flatten()
            if not len(eligible):
                losses.append((query[i].sum() + query2[i].sum()) * 0)
                continue
            count = min(config['negative_count'], len(eligible))
            selected = eligible[torch.argsort(score[i, eligible], descending=True, stable=True)[:count]]
            negatives = keys[selected].detach()
            terms = []
            for q in (query[i], query2[i]):
                logits = torch.cat(((q * positive[i]).sum().view(1), negatives @ q)) / config['temperature']
                terms.append(torch.logsumexp(logits, dim=0) - logits[0])
            losses.append((terms[0] + terms[1]) * .5)
            used += 1
            negative_count += count
        return torch.stack(losses).mean(), {'anchors': used, 'negatives': negative_count}
