"""Label-independent frozen pooling and matched linear readouts."""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ARMS = ('uniform', 'evidence', 'shuffled')
FEATURE_KEYS = ('global', *ARMS, 'native_probs')


def text_mask(input_ids, attention_mask, special_ids):
    mask = attention_mask.bool().clone()
    for token in special_ids:
        mask &= input_ids.ne(token)
    return mask


def permutation_indices(mask, row_ids, model_seed, permutation_seed):
    cpu = mask.cpu()
    if len(cpu) != len(row_ids):
        raise ValueError('Row IDs do not align with masks')
    indices = torch.arange(cpu.shape[1]).repeat(len(cpu), 1)
    for i, ident in enumerate(row_ids):
        positions = cpu[i].nonzero().flatten()
        n = len(positions)
        if n > 1:
            digest = hashlib.sha256(f'{permutation_seed}:{model_seed}:{ident}'.encode()).digest()
            generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], 'big') % (2**63 - 1))
            order = torch.randperm(n, generator=generator)
            if torch.equal(order, torch.arange(n)):
                order = torch.roll(order, 1)
            indices[i, positions] = positions[order]
    return indices.to(mask.device)


@torch.no_grad()
def representations(hidden, span_logits, input_ids, attention_mask, row_ids, model_seed, permutation_seed, special_ids):
    if hidden.shape[:2] != input_ids.shape or span_logits.shape != (*input_ids.shape, 2):
        raise ValueError('Hidden/span/input shapes do not align')
    if not torch.isfinite(hidden).all() or not torch.isfinite(span_logits).all():
        raise ValueError('Nonfinite source outputs')
    h = hidden.float()
    global_mask = attention_mask.float()
    global_mean = (h * global_mask.unsqueeze(-1)).sum(1) / global_mask.sum(1).clamp_min(1).unsqueeze(-1)
    valid = text_mask(input_ids, attention_mask, special_ids)
    weights = span_logits.float().softmax(-1)[..., 1] * valid
    perm = permutation_indices(valid, row_ids, model_seed, permutation_seed)
    shuffled = weights.gather(1, perm)

    def pool(w):
        mass = w.sum(1, keepdim=True)
        value = (h * w.unsqueeze(-1)).sum(1) / mass.clamp_min(1e-12)
        return torch.where(mass > 1e-12, value, global_mean)

    return {'global': global_mean, 'uniform': pool(valid.float()),
            'evidence': pool(weights), 'shuffled': pool(shuffled)}


def normalization(train_global):
    values = np.asarray(train_global, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid train global features')
    mean, scale = values.mean(0), values.std(0)
    scale[scale < 1e-12] = 1.0
    return mean, scale


def design(features, arm, mean, scale):
    if arm not in ARMS:
        raise ValueError('Unknown readout arm')
    blocks = [(np.asarray(features[k], dtype=np.float64) - mean) / scale for k in ('global', arm)]
    result = np.concatenate(blocks, axis=1)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite readout features')
    return result


def fit_head(train_x, labels, dev_x, config):
    if set(np.unique(labels)) != {0, 1, 2}:
        raise ValueError('Three native classes are required')
    with threadpool_limits(limits=4), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model = LogisticRegression(**config)
        model.fit(train_x, labels)
        probabilities = model.predict_proba(dev_x)
    convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    return model, probabilities, convergence


def replay_head(features, arm, coefficients, intercept, mean, scale):
    logits = design(features, arm, mean, scale) @ coefficients.T + intercept
    logits -= logits.max(1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(1, keepdims=True)
