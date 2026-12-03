"""Normalised program logits, categorical execution, and full-batch leave-one-out."""
from __future__ import annotations

import math
from dataclasses import replace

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


class ContinuousNLIProducer(NormalisedNLIProducer):
    """Signed continuous controls, retaining the categorical model's scalar skip gate.

    Coordinate0 is the skip probability. The remaining signed coefficients are
    projected by the same independent512x128 interpreter matrix as the control.
    Gumbel sampling affects the shared skip gate, not the continuous vector.
    """

    def from_embeddings(self, embeddings):
        scores = self.score_norm(self.head(embeddings))
        reference, _diagnostics = channel_values(scores, replace(self.config, channel="relaxed"),
                                                 training=self.training)
        skip = reference[..., :1]
        # Match the scale of a near-uniform categorical control at initialisation:
        # norm(scores[1:]/(V-1)) is approximately 1/sqrt(V-1).
        coefficients = scores[..., 1:] / (self.config.alphabet_size - 1)
        values = torch.cat((skip, (1 - skip) * coefficients), -1)
        return Program(values, torch.ones(values.shape[:2], dtype=torch.bool, device=values.device),
                       "continuous", {"skip_probability": skip.squeeze(-1), "normalised_scores": scores})


def temperatures(annealing, update):
    """Absolute update schedule: first update starts hot, declared last reaches end."""
    if annealing["strategy"] != "exponential" or annealing["steps"] < 2:
        raise ValueError("Expected exponential annealing over at least two updates")
    fraction = min(max(update - 1, 0) / (annealing["steps"] - 1), 1.)
    result = {}
    for name in ("producer", "interpreter"):
        start, end = annealing[name]["start"], annealing[name]["end"]
        if not (math.isfinite(start) and math.isfinite(end) and start >= end > 0):
            raise ValueError("Temperatures must be finite, positive and non-increasing")
        result[name] = start * (end / start) ** fraction
    return result


def set_temperatures(producer, consumer, annealing, update):
    if annealing is None:
        return {"producer": producer.config.temperature, "interpreter": consumer.config.temperature}
    values = temperatures(annealing, update)
    producer.config = replace(producer.config, temperature=values["producer"])
    consumer.config = replace(consumer.config, temperature=values["interpreter"])
    return values


def make_pair(config, annealing=None):
    if config.consumer_mode != "categorical":
        raise ValueError("This control requires categorical execution")
    if config.channel == "continuous":
        if (annealing is None or not config.sample_relaxed or config.categorical_state != "soft"
                or config.continuous_dim != config.alphabet_size or config.skip_id != 0
                or config.alphabet_size < 2):
            raise ValueError("Continuous control requires matched dimensions, soft states and skip0")
        producer = ContinuousNLIProducer(config)
        # Construct the exact same independently initialised parameter tensors as categorical.
        consumer = CategoricalConsumer(replace(config, channel="relaxed"))
        consumer.config = config
        set_temperatures(producer, consumer, annealing, 0)
        return producer, consumer
    if annealing is None:
        if config.sample_relaxed or config.temperature != 1:
            raise ValueError("The fixed control requires temperature1, no Gumbel")
        if config.channel not in {"discrete", "relaxed"}:
            raise ValueError("Expected hard STE or deterministic softmax control")
    elif config.channel != "relaxed" or not config.sample_relaxed or config.categorical_state != "soft":
        raise ValueError("Annealing requires soft Gumbel in producer and interpreter, without STE")
    producer, consumer = NormalisedNLIProducer(config), CategoricalConsumer(config)
    set_temperatures(producer, consumer, annealing, 0)
    return producer, consumer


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


def objective(producer, consumer, x, y, reuse_weight=1e-5, *, return_components=False):
    """Exact all-fold objective; regulariser uses the full batch separately per fold."""
    batch, count, length = x.shape
    embeddings = loo_embeddings(producer, x, y)
    program = producer.from_embeddings(embeddings.flatten(0, 1))
    prediction = consumer(x.reshape(batch * count, length), program)
    token_nll = F.cross_entropy(prediction.flatten(0, 1), y.reshape(-1),
                                ignore_index=producer.config.pad_id, reduction="none")
    # Eq.2 is sequence negative log-likelihood: sum positions, average specifications/folds.
    nll = token_nll.reshape(batch, count, length).sum(-1).mean()
    if producer.config.channel == "continuous":
        if reuse_weight != 0:
            raise ValueError("A continuous interface has no symbol-reuse penalty")
        reuse = program.values.sum() * 0
    else:
        probabilities = program.diagnostics["probabilities"].reshape(
            batch, count, producer.config.program_length, producer.config.alphabet_size)
        reuse = torch.stack([expected_unique(probabilities[:, fold]) for fold in range(count)]).mean()
    detail = {"nll": nll.detach(), "reuse": reuse.detach(), "program": program.detached()}
    if return_components:
        detail.update(nll_graph=nll, reuse_graph=reuse)
    return nll + reuse_weight * reuse, detail
