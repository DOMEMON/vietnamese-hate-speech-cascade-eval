"""Matched simple classifier with optional span supervision, independent of targets."""
from __future__ import annotations

import torch
from torch import nn

from .model import joint_loss as main_joint_loss, masked_ce
from .native_baselines import LinearBaseline
from .vicorpreviews_data import read_native_views, load_native_tensors
from tools.audit_common import ROOT, read_json

ARMS = {'l0': 0.0, 'ls': 0.1}
REFERENCE = 'experiments/vicorpreviews_native_v1/resolved_configs/ms.json'


class LinearSpan(LinearBaseline):
    def __init__(self, config, encoder=None):
        super().__init__(config, encoder)
        self.span_head = nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return {'main': self.classifier(self.dropout(pooled)), 'spans': self.span_head(hidden)}


def joint_loss(first, second, batch, config, main_weights=None, span_weights=None):
    main = main_joint_loss({'main': first['main']}, {'main': second['main']}, batch, config, main_weights)
    span = 0.5 * (masked_ce(first['spans'], batch['span_labels'], span_weights)
                  + masked_ce(second['spans'], batch['span_labels'], span_weights))
    return main + config['span_loss_weight'] * span


def validate_config(config):
    arm = config.get('linear_span_arm')
    base = read_json(ROOT / REFERENCE)
    if (arm not in ARMS or config['span_loss_weight'] != ARMS[arm]
            or config['test_evaluation_allowed'] or config['variants'] != ['mean_span']
            or config['reference_config'] != REFERENCE or config['epochs'] not in (1, 5)):
        raise ValueError('Linear/span scope mismatch')
    changes = {key for key in base.keys() | config.keys() if base.get(key) != config.get(key)}
    allowed = {'experiment_id', 'output_dir', 'smoke_output_dir', 'linear_span_arm',
               'reference_config', 'variants', 'span_loss_weight', 'epochs', 'train_limit',
               'dev_limit', 'aux_dev_limit', 'progress_every_updates', 'checkpoint_every_updates'}
    if changes - allowed:
        raise ValueError(f'Frozen training/data recipe changed: {changes - allowed}')


def load_data(config):
    validate_config(config)
    native = dict(read_json(ROOT / REFERENCE), train_limit=config['train_limit'], dev_limit=config['dev_limit'])
    views, fingerprints, _ = read_native_views(native)
    datasets, audits = load_native_tensors(views, fingerprints, native)
    if audits['train']['target_annotation_rows'] or not audits['train']['positive_span_tokens']:
        raise ValueError('Missing span support or unexpected target supervision')
    return views, fingerprints, datasets, audits
