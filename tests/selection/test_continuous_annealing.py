import copy

import pytest
import torch
from torch.nn import functional as F

from experiments.object_selection.continuous_annealing import (
    annealing_state,
    messages,
    transform_raw,
)
from experiments.object_selection.model import SelectionConsumer, SelectionProducer

SPEC = {
    "start_update": 5120,
    "end_update": 11520,
    "initial_temperature": 2.0,
    "final_temperature": 0.1,
}


def test_delayed_transition_boundaries_and_raw_warmup():
    raw = torch.tensor([[[-3.0, 0.2, 4.0, 1.0]]], requires_grad=True)
    for step in [0, 1, 5119, 5120]:
        state = annealing_state(SPEC, step, 12800, "annealed")
        z = transform_raw(raw, state)
        assert z.channel == "continuous" and z.values is raw
    state = annealing_state(SPEC, 5121, 12800, "annealed")
    assert state["mix"] == pytest.approx(1 / 6400) and not state["hard"]
    z = transform_raw(raw, state)
    assert (z.values - raw).abs().max() < 0.001
    z.values.sum().backward()
    assert torch.isfinite(raw.grad).all()
    state = annealing_state(SPEC, 11520, 12800, "annealed")
    assert state["mix"] == 1 and not state["hard"] and state["temperature"] == pytest.approx(0.1)
    torch.testing.assert_close(transform_raw(raw, state).values.sum(-1), torch.ones((1, 1)))
    state = annealing_state(SPEC, 11521, 12800, "annealed")
    assert state["hard"] and transform_raw(raw, state).channel == "discrete"
    torch.testing.assert_close(
        transform_raw(raw, state).values, F.one_hot(raw.argmax(-1), 4).float()
    )
    assert annealing_state(SPEC, 12800, 12800, "continuous")["mix"] == 0
    for bad in [
        dict(SPEC, start_update=0),
        dict(SPEC, end_update=12800),
        dict(SPEC, final_temperature=0),
    ]:
        with pytest.raises(ValueError):
            annealing_state(bad, 1, 12800, "annealed")


def test_original_continuous_architecture_and_gradient_are_exact():
    torch.manual_seed(100)
    p = SelectionProducer(condition="continuous", slots=16, alphabet=8)
    image = torch.randint(256, (2, 3, 32, 32), dtype=torch.uint8)
    q = copy.deepcopy(p)
    original = q(image)
    z = messages(p, image, annealing_state(SPEC, 5120, 12800, "annealed"))
    assert z.channel == "continuous"
    torch.testing.assert_close(z.values, original.values, rtol=0, atol=0)
    weights = torch.randn_like(z.values)
    (z.values * weights).sum().backward()
    (original.values * weights).sum().backward()
    for a, b in zip(p.parameters(), q.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    wrong = SelectionProducer(slots=16, alphabet=8, score_normalisation="slot_layernorm")
    with pytest.raises(ValueError):
        messages(wrong, image, annealing_state(SPEC, 1, 12800, "annealed"))


def test_shared_adam_fork_preserves_exact_next_continuous_update():
    torch.manual_seed(24)
    p = SelectionProducer(condition="continuous", slots=3, alphabet=4)
    c = SelectionConsumer(condition="continuous", slots=3, alphabet=4)
    params = list(p.parameters()) + list(c.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    batch = {
        "goal": torch.randint(256, (2, 3, 32, 32), dtype=torch.uint8),
        "candidates": torch.randint(256, (2, 3, 3, 32, 32), dtype=torch.uint8),
        "target": torch.tensor([0, 2]),
    }

    def update(p, c, opt):
        opt.zero_grad()
        loss = F.cross_entropy(c(batch["candidates"], p(batch["goal"])), batch["target"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(p.parameters()) + list(c.parameters()), 1)
        opt.step()

    for _ in range(3):
        update(p, c, opt)
    q, d = copy.deepcopy(p), copy.deepcopy(c)
    fork = torch.optim.Adam(list(q.parameters()) + list(d.parameters()), lr=1e-3)
    fork.load_state_dict(copy.deepcopy(opt.state_dict()))
    update(p, c, opt)
    update(q, d, fork)
    for a, b in zip(
        list(p.parameters()) + list(c.parameters()), list(q.parameters()) + list(d.parameters())
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert {int(s["step"]) for s in fork.state.values()} == {4}
