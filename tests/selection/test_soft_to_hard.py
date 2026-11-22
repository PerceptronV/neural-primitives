import copy
from itertools import pairwise

import pytest
import torch
from torch.nn import functional as F

from experiments.object_selection.contrastive_cycle import RampedContrastiveCycleObjective
from experiments.object_selection.model import SelectionConsumer, SelectionProducer
from experiments.object_selection.soft_to_hard import (
    channel_from_logits,
    channel_schedule,
    training_messages,
)

SPEC = {"initial_temperature": 2.0, "final_temperature": 0.1, "soft_updates": 4000}


def test_schedule_soft_endpoint_hard_boundary_and_guards():
    assert channel_schedule(SPEC, 1, 5000, "annealed") == (2.0, False)
    assert channel_schedule(SPEC, 4000, 5000, "annealed") == (0.1, False)
    assert channel_schedule(SPEC, 4001, 5000, "annealed") == (0.1, True)
    assert channel_schedule(SPEC, 5000, 5000, "annealed") == (0.1, True)
    assert all(channel_schedule(SPEC, i, 5000, "hard") == (1.0, True) for i in [1, 4000, 5000])
    temperatures = [channel_schedule(SPEC, i, 5000, "annealed")[0] for i in range(1, 5001)]
    assert all(a >= b for a, b in pairwise(temperatures))
    for bad in [
        dict(SPEC, soft_updates=5000),
        dict(SPEC, final_temperature=0),
        dict(SPEC, initial_temperature=float("nan")),
    ]:
        with pytest.raises(ValueError):
            channel_schedule(bad, 1, 5000, "annealed")
    with pytest.raises(ValueError):
        channel_schedule(SPEC, 0, 5000, "annealed")


def test_genuine_soft_forward_and_temperature_gradients():
    logits = torch.tensor([[[1.0, 0.2, -0.5, 0.0]]], requires_grad=True)
    soft = channel_from_logits(logits, 2.0, False)
    assert soft.channel == "relaxed" and torch.all((soft.values > 0) & (soft.values < 1))
    weights = torch.tensor([[[1.0, 2.0, 4.0, 8.0]]])
    grad = torch.autograd.grad((soft.values * weights).sum(), logits)[0]
    reference = torch.autograd.grad(((logits / 2).softmax(-1) * weights).sum(), logits)[0]
    torch.testing.assert_close(grad, reference)
    assert grad.abs().sum() > 0
    hard = channel_from_logits(logits, 0.1, True).validate(hard=True)
    torch.testing.assert_close(hard.values, F.one_hot(logits.argmax(-1), 4).float())
    grad = torch.autograd.grad((hard.values * weights).sum(), logits)[0]
    ref = torch.autograd.grad(((logits / 0.1).softmax(-1) * weights).sum(), logits)[0]
    torch.testing.assert_close(grad, ref)


def test_hard_path_matches_historical_and_auxiliary_targets_stay_detached():
    torch.manual_seed(77)
    p = SelectionProducer(slots=3, alphabet=4, score_normalisation="slot_layernorm")
    c = SelectionConsumer(slots=3, alphabet=4)
    q = copy.deepcopy(p)
    b = {
        "goal": torch.randint(256, (2, 3, 32, 32), dtype=torch.uint8),
        "candidates": torch.randint(256, (2, 3, 3, 32, 32), dtype=torch.uint8),
        "target": torch.tensor([0, 2]),
    }
    z, targets = training_messages(p, b["goal"], 1.0, True)
    original = q(b["goal"])
    torch.testing.assert_close(z.values, original.values, rtol=0, atol=0)
    weights = torch.randn_like(z.values)
    (z.values * weights).sum().backward()
    (original.values * weights).sum().backward()
    for a, d in zip(p.parameters(), q.parameters()):
        torch.testing.assert_close(a.grad, d.grad, rtol=0, atol=0)
    assert targets.values.requires_grad is False
    for hard, temp in [(False, 2.0), (True, 0.1)]:
        p.zero_grad()
        c.zero_grad()
        z, targets = training_messages(p, b["goal"], temp, hard)
        obj = RampedContrastiveCycleObjective(0.1, 0.1, p, c, 0.5, 8, 0.01)
        loss = obj(p, targets, c(b["candidates"], z), b)
        obj.backward(loss)
        assert all(
            v.grad is not None and torch.isfinite(v.grad).all()
            for v in list(p.parameters()) + list(c.parameters())
        )
        assert sum(v.grad.abs().sum() for v in p.parameters()) > 0
        for group in obj.history[-1]["cycle_gradient_clipping"].values():
            assert (
                group["weighted_cycle_gradient_l2_after_clip"]
                <= group["cycle_gradient_limit_l2"] + 1e-12
            )
