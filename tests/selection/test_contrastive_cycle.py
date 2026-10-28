import math

import pytest
import torch
from torch.nn import functional as F

from experiments.object_selection.contrastive_cycle import (
    ContrastiveCycleObjective,
    contrastive_cycle_components,
)
from experiments.object_selection.model import SelectionConsumer, SelectionProducer


def test_negative_term_prefers_correct_candidate_and_has_opposing_gradients():
    # All candidates initially identical: CE is log(N), but gradients distinguish
    # the correct index from negatives. Detached goal receives no gradient.
    logits = torch.zeros(1, 3, 2, 4, requires_grad=True)
    goal = F.one_hot(torch.zeros(1, 2, dtype=torch.long), 4).float().requires_grad_()
    selection = torch.zeros(1, 3, requires_grad=True)
    target = torch.tensor([1])
    positive, negative = contrastive_cycle_components(logits, goal, selection, target, 0.1)
    assert positive.item() == pytest.approx(math.log(4))
    assert negative.item() == pytest.approx(math.log(3))
    grad, goal_grad = torch.autograd.grad(negative, (logits, goal), allow_unused=True)
    assert goal_grad is None
    assert (grad[0, 1, :, 0] < 0).all()
    assert (grad[0, [0, 2], :, 0] > 0).all()
    improved = logits.detach() - 0.1 * grad
    _, after = contrastive_cycle_components(improved, goal, selection, target, 0.1)
    assert after < negative
    perm = torch.tensor([2, 0, 1])
    _, permuted = contrastive_cycle_components(
        improved[:, perm], goal, selection[:, perm], torch.tensor([2]), 0.1
    )
    torch.testing.assert_close(after, permuted)
    for temp in [0, -1, float("nan")]:
        with pytest.raises(ValueError):
            contrastive_cycle_components(logits, goal, selection, target, temp)


def test_real_constant_objective_clips_combined_auxiliary_and_keeps_diagnostics_pure():
    torch.manual_seed(87)
    p = SelectionProducer(slots=3, alphabet=4, score_normalisation="slot_layernorm")
    c = SelectionConsumer(slots=3, alphabet=4)
    batch = {
        "goal": torch.randint(256, (2, 3, 32, 32), dtype=torch.uint8),
        "candidates": torch.randint(256, (2, 3, 3, 32, 32), dtype=torch.uint8),
        "target": torch.tensor([0, 2]),
    }
    obj = ContrastiveCycleObjective(0.1, 0.1, p, c, 0.5)
    for step in range(1, 4):
        z = p(batch["goal"]).validate(hard=True)
        pred = c(batch["candidates"], z)
        task, auxiliary = obj.components(p, z, pred, batch)
        assert obj.completed == step - 1 and obj._training_losses is None
        params = list(p.parameters()) + list(c.parameters())
        gt = torch.autograd.grad(task, params, retain_graph=True)
        ga = torch.autograd.grad(0.1 * auxiliary, params, retain_graph=True)
        loss = obj(p, z, pred, batch)
        torch.testing.assert_close(loss, task + 0.1 * auxiliary)
        obj.backward(loss)
        assert obj.weight == 0.1 and obj.completed == step
        offset = 0
        for group in obj.groups.values():
            tg, ag = gt[offset : offset + len(group)], ga[offset : offset + len(group)]
            norm = lambda xs: (
                torch.stack([x.double().square().sum() for x in xs]).sum().sqrt().item()
            )
            scale = min(1.0, 0.5 * norm(tg) / norm(ag))
            for param, t, a in zip(group, tg, ag):
                torch.testing.assert_close(param.grad, t + scale * a, atol=1e-8, rtol=1e-5)
            offset += len(group)
        row = obj.history[-1]
        assert row["auxiliary_loss"] == pytest.approx(
            row["expected_cycle_loss_mean_token"] + row["contrastive_loss"]
        )
        assert row["contrastive_weight"] == row["cycle_weight"] == 0.1
        assert obj._training_losses is None
