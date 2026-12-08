from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel


class CnnPooler(nn.Module):
    # Architecture and window masking follow the frozen phase3 PAC baseline.
    def __init__(self, hidden_size, filters, kernels, dropout):
        super().__init__()
        self.kernels = kernels
        self.convs = nn.ModuleList(nn.Conv1d(hidden_size, filters, k, bias=False) for k in kernels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden, attention_mask):
        values = (hidden * attention_mask.unsqueeze(-1)).transpose(1, 2)
        mask = attention_mask.unsqueeze(1).float()
        outputs = []
        for kernel, conv in zip(self.kernels, self.convs):
            convolved = F.relu(conv(values))
            valid = F.conv1d(mask, torch.ones(1, 1, kernel, device=mask.device)).eq(float(kernel))
            pooled = convolved.masked_fill(~valid, -1e4).max(-1).values
            outputs.append(torch.where(valid.squeeze(1).any(-1).unsqueeze(-1), pooled, torch.zeros_like(pooled)))
        return self.dropout(torch.cat(outputs, -1))


class JournalPAC(nn.Module):
    def __init__(self, config: dict, variant: str, encoder=None):
        super().__init__()
        if variant not in {"pac", "multitask", "target_attention"}:
            raise ValueError("Unknown variant")
        self.variant = variant
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(
            config["model_name"], revision=config["model_revision"],
            local_files_only=config["local_files_only"], use_safetensors=False,
        )
        if config.get("gradient_checkpointing") and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        hidden = self.encoder.config.hidden_size
        self.query_size = hidden // 2
        self.attention_dropout = nn.Dropout(config["dropout"])
        self.attention_projection = nn.Linear(hidden, self.query_size)
        self.attention_scorer = nn.Linear(self.query_size, 1)
        self.pool_dropout = nn.Dropout(config["dropout"])
        self.cnn = CnnPooler(hidden, config["cnn_filters"], config["cnn_kernels"], config["dropout"])
        feature_size = hidden + config["cnn_filters"] * len(config["cnn_kernels"])
        self.classifier = nn.Linear(feature_size, 3)
        if variant != "pac":
            self.queries = nn.Embedding(5, self.query_size)
            nn.init.normal_(self.queries.weight, std=0.02)
            self.target_heads = nn.ModuleList(nn.Linear(feature_size, 4) for _ in range(5))
            self.span_head = nn.Linear(hidden, 2)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        projected = self.attention_projection(self.attention_dropout(hidden))
        if self.variant == "target_attention":
            scores = self.attention_scorer(torch.tanh(projected.unsqueeze(1) + self.queries.weight[None, :, None, :])).squeeze(-1)
            weights = scores.masked_fill(attention_mask[:, None, :].eq(0), -1e4).softmax(-1)
            pooled = torch.einsum("btl,blh->bth", weights, hidden)
        else:
            scores = self.attention_scorer(torch.tanh(projected)).squeeze(-1)
            weights = scores.masked_fill(attention_mask.eq(0), -1e4).softmax(-1)
            shared = (hidden * weights.unsqueeze(-1)).sum(1)
            if self.variant == "pac":
                pooled = shared.unsqueeze(1)
            else:
                # The matched control conditions AFTER pooling; it cannot select target-specific tokens.
                offsets = F.pad(self.queries.weight, (0, hidden.shape[-1] - self.query_size))
                pooled = shared[:, None, :] + offsets[None, :, :]
        pooled = self.pool_dropout(pooled)
        local = self.cnn(hidden, attention_mask)
        result = {"main": self.classifier(torch.cat([pooled.mean(1), local], -1))}
        if self.variant != "pac":
            result["targets"] = torch.stack([
                head(torch.cat([pooled[:, t], local], -1)) for t, head in enumerate(self.target_heads)
            ], 1)
            result["spans"] = self.span_head(hidden)
        return result


def masked_ce(logits, labels, weights=None):
    selected = labels.ne(-100)
    if not selected.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[selected].float(), labels[selected], weight=weights)


def symmetric_kl(first, second):
    a, b = F.log_softmax(first.float(), -1), F.log_softmax(second.float(), -1)
    return 0.5 * (F.kl_div(a, b.exp(), reduction="batchmean") + F.kl_div(b, a.exp(), reduction="batchmean"))


def joint_loss(first, second, batch, config, main_weights=None, span_weights=None):
    main = 0.5 * (masked_ce(first["main"], batch["main_labels"], main_weights)
                  + masked_ce(second["main"], batch["main_labels"], main_weights))
    total = main + config["rdrop_alpha"] * symmetric_kl(first["main"], second["main"])
    if "targets" in first:
        target = 0.5 * (masked_ce(first["targets"], batch["target_labels"])
                        + masked_ce(second["targets"], batch["target_labels"]))
        span = 0.5 * (masked_ce(first["spans"], batch["span_labels"], span_weights)
                      + masked_ce(second["spans"], batch["span_labels"], span_weights))
        total = total + config["target_loss_weight"] * target + config["span_loss_weight"] * span
    return total
