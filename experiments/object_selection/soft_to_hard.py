"""Isolated soft-forward annealing with an explicitly hard consolidation phase.

Historical SelectionProducer defaults stay unchanged. Auxiliary targets remain
hard detached argmax tokens even when the task decoder receives probabilities.
"""

import math

import torch
from torch.nn import functional as F

from language_regularisation.common.interfaces import Program, straight_through


def channel_schedule(spec, step, total, mode):
    if mode not in {"hard", "annealed"}:
        raise ValueError("Unknown channel mode")
    end = spec["soft_updates"]
    initial, final = spec["initial_temperature"], spec["final_temperature"]
    if (
        type(end) is not int
        or not 2 <= end < total
        or not all(math.isfinite(x) and x > 0 for x in [initial, final])
        or initial <= final
        or type(step) is not int
        or not 1 <= step <= total
    ):
        raise ValueError("Invalid soft-to-hard schedule")
    if mode == "hard":
        return 1.0, True
    fraction = min(1.0, (step - 1) / (end - 1))
    temperature = initial * (final / initial) ** fraction
    return temperature, step > end


def channel_from_logits(logits, temperature, hard):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Positive finite temperature required")
    values = straight_through(logits, temperature) if hard else (logits / temperature).softmax(-1)
    return Program(
        values,
        torch.ones(values.shape[:2], dtype=torch.bool, device=values.device),
        "discrete" if hard else "relaxed",
    ).validate()


def training_messages(producer, images, temperature, hard):
    if (
        producer.condition != "learned"
        or producer.estimator != "softmax"
        or producer.exploration_scale
    ):
        raise ValueError("Deterministic learned softmax producer required")
    logits = producer.score_transform(
        producer.head(producer.vision(images)).reshape(-1, producer.slots, producer.alphabet)
    )
    program = channel_from_logits(logits, temperature, hard)
    targets = F.one_hot(logits.detach().argmax(-1), producer.alphabet).to(logits)
    return program, Program(targets, program.mask, "discrete").validate(hard=True)
