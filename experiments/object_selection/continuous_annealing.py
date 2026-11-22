"""Raw continuous warm-up, smooth simplex transition, then hard consolidation."""

import math

import torch

from language_regularisation.common.interfaces import Program, straight_through


def annealing_state(spec, step, total, mode):
    start, end = spec["start_update"], spec["end_update"]
    first, last = spec["initial_temperature"], spec["final_temperature"]
    if (
        mode not in {"continuous", "annealed"}
        or type(step) is not int
        or not 0 <= step <= total
        or type(start) is not int
        or type(end) is not int
        or not 0 < start < end < total
        or not all(math.isfinite(t) and t > 0 for t in [first, last])
        or first <= last
    ):
        raise ValueError("Invalid continuous-to-hard schedule")
    if mode == "continuous" or step <= start:
        return {"phase": "continuous", "mix": 0.0, "temperature": first, "hard": False}
    fraction = min(1.0, (step - start) / (end - start))
    return {
        "phase": "hard" if step > end else "transition",
        "mix": fraction,
        "temperature": first * (last / first) ** fraction,
        "hard": step > end,
    }


def transform_raw(raw, state):
    mix, temperature, hard = state["mix"], state["temperature"], state["hard"]
    if (
        not 0 <= mix <= 1
        or not math.isfinite(temperature)
        or temperature <= 0
        or (hard and mix != 1)
    ):
        raise ValueError("Invalid communication state")
    if mix == 0:
        values, channel = raw, "continuous"
    elif hard:
        values, channel = straight_through(raw, temperature), "discrete"
    else:
        probabilities = (raw / temperature).softmax(-1)
        values = (1 - mix) * raw + mix * probabilities
        # The intermediate mixture may be negative: this is continuous communication,
        # not a claimed probability vector until mix reaches one.
        channel = "relaxed" if mix == 1 else "continuous"
    return Program(
        values, torch.ones(raw.shape[:2], dtype=torch.bool, device=raw.device), channel
    ).validate()


def messages(producer, images, state):
    if producer.condition != "continuous" or producer.score_normalisation is not None:
        raise ValueError("Unnormalised continuous architecture required")
    return transform_raw(producer(images).values, state)
