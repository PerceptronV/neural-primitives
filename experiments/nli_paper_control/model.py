"""Normalised program logits, categorical execution, and full-batch leave-one-out."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from language_regularisation.common.interfaces import Program
from language_regularisation.models.symbolic.nli.producer import NLIProducer
from language_regularisation.models.symbolic.shared.channel import channel_values
from language_regularisation.models.symbolic.shared.consumers import CategoricalConsumer


class NormalisedNLIProducer(NLIProducer):
    """The cube experiment's fixed per-slot score normalisation, after the head."""

    def __init__(self, config):
        super().__init__(config)
        self.score_norm = nn.LayerNorm(config.alphabet_size, eps=1e-4, elementwise_affine=False)

    def from_embeddings(self, embeddings):
        scores = self.score_norm(self.head(embeddings))
        values, diagnostics = channel_values(scores, self.config, training=self.training)
        diagnostics["normalised_scores"] = scores
        return Program(values, torch.ones(values.shape[:2], dtype=torch.bool, device=values.device),
                       self.config.channel, diagnostics)


def make_pair(config):
    if config.consumer_mode != "categorical" or config.sample_relaxed or config.temperature != 1:
        raise ValueError("This control requires categorical execution, fixed temperature1, no Gumbel")
    if config.channel not in {"discrete", "relaxed"}:
        raise ValueError("Expected hard STE or deterministic softmax control")
    return NormalisedNLIProducer(config), CategoricalConsumer(config)


def loo_embeddings(producer, x, y):
    """Encode each pair once; each folded program excludes its own target pair."""
    if x.shape != y.shape or x.ndim != 3 or x.shape[1] < 2:
        raise ValueError("Expected matching B,M,T evidence with at least two pairs")
    batch, count, length = x.shape
    # Pair encoding is independent across examples: no dropout or batch statistics.
    encoded = producer.support_embeddings(x.reshape(batch * count, 1, length),
                                          y.reshape(batch * count, 1, length))
    encoded = encoded.reshape(batch, count, producer.config.program_length, producer.config.width)
    # Explicit exclusion, rather than sum-minus-self, prevents floating-point self leakage.
    return torch.stack([encoded[:, [j for j in range(count) if j != fold]].mean(1)
                        for fold in range(count)], 1)


def expected_unique(probabilities):
    """Appendix H statistic over a complete B × slots probability table."""
    return (1 - (1 - probabilities).flatten(0, 1).prod(0)).sum()


def objective(producer, consumer, x, y, reuse_weight=1e-5):
    """Exact all-fold objective; regulariser uses the full batch separately per fold."""
    batch, count, length = x.shape
    embeddings = loo_embeddings(producer, x, y)
    program = producer.from_embeddings(embeddings.flatten(0, 1))
    prediction = consumer(x.reshape(batch * count, length), program)
    token_nll = F.cross_entropy(prediction.flatten(0, 1), y.reshape(-1),
                                ignore_index=producer.config.pad_id, reduction="none")
    # Eq.2 is sequence negative log-likelihood: sum positions, average specifications/folds.
    nll = token_nll.reshape(batch, count, length).sum(-1).mean()
    probabilities = program.diagnostics["probabilities"].reshape(
        batch, count, producer.config.program_length, producer.config.alphabet_size)
    reuse = torch.stack([expected_unique(probabilities[:, fold]) for fold in range(count)]).mean()
    return nll + reuse_weight * reuse, {"nll": nll.detach(), "reuse": reuse.detach(),
                                      "program": program.detached()}
