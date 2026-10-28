import pytest
import torch

from experiments.object_selection.cycle_gradient_clip import (
    GradientClippedCycleObjective,
    assign_cycle_clipped_gradients,
)
from experiments.object_selection.model import SelectionConsumer, SelectionProducer


def test_per_module_clip_preserves_main_gradient_and_small_auxiliary():
    p = torch.nn.Parameter(torch.ones(2, dtype=torch.double))
    c = torch.nn.Parameter(torch.ones(2, dtype=torch.double))
    task = (p * torch.tensor([3.0, 4.0])).sum() + 2 * c[1]
    cycle = (p * torch.tensor([30.0, 40.0])).sum() + c[1]
    report = assign_cycle_clipped_gradients(task, cycle, {"encoder": [p], "decoder": [c]}, 0.5)
    torch.testing.assert_close(p.grad, torch.tensor([4.5, 6.0], dtype=torch.double))
    torch.testing.assert_close(c.grad, torch.tensor([0.0, 3.0], dtype=torch.double))
    assert report["encoder"]["cycle_gradient_scale"] == 0.05
    assert report["decoder"]["cycle_gradient_scale"] == 1


def test_zero_task_gradient_and_unused_parameters():
    p = torch.nn.Parameter(torch.ones(2))
    unused = torch.nn.Parameter(torch.ones(1))
    report = assign_cycle_clipped_gradients((p * 0).sum(), p.sum(), {"encoder": [p, unused]}, 0.5)
    torch.testing.assert_close(p.grad, torch.zeros_like(p))
    assert unused.grad is None and report["encoder"]["cycle_gradient_scale"] == 0
    with pytest.raises(ValueError):
        assign_cycle_clipped_gradients(p.sum(), p.sum(), {"a": [p], "b": [p]}, 0.5)
    with pytest.raises(ValueError):
        assign_cycle_clipped_gradients(p.sum(), p.sum(), {"a": [p]}, float("nan"))


def test_real_cycle_clipped_gradients_match_independent_autograd():
    torch.manual_seed(87)
    p = SelectionProducer(slots=3, alphabet=4, score_normalisation="slot_layernorm")
    c = SelectionConsumer(slots=3, alphabet=4)
    batch = {
        "goal": torch.randint(256, (2, 3, 32, 32), dtype=torch.uint8),
        "candidates": torch.randint(256, (2, 3, 3, 32, 32), dtype=torch.uint8),
        "target": torch.tensor([0, 2]),
    }
    objective = GradientClippedCycleObjective("expected", 0.1, 3, 0.01, p, c, 0.5)
    z = p(batch["goal"]).validate(hard=True)
    prediction = c(batch["candidates"], z)
    task, cycle = objective.components(p, z, prediction, batch)
    assert objective.completed == 0 and objective._training_losses is None
    params = list(p.parameters()) + list(c.parameters())
    gt = torch.autograd.grad(task, params, retain_graph=True)
    gc = torch.autograd.grad(0.001 * cycle, params, retain_graph=True)
    loss = objective(p, z, prediction, batch)
    torch.testing.assert_close(loss, task + 0.001 * cycle)
    objective.backward(loss)
    offset = 0
    for name, group in objective.groups.items():
        tg, cg = gt[offset : offset + len(group)], gc[offset : offset + len(group)]
        norm = lambda gs: torch.stack([g.double().square().sum() for g in gs]).sum().sqrt().item()
        scale = min(1.0, 0.5 * norm(tg) / norm(cg))
        for parameter, main, aux in zip(group, tg, cg):
            torch.testing.assert_close(parameter.grad, main + scale * aux, rtol=1e-5, atol=1e-8)
        diagnostic = objective.history[-1]["cycle_gradient_clipping"][name]
        assert diagnostic["weighted_cycle_gradient_l2_after_clip"] <= 0.5 * norm(tg) * (1 + 1e-12)
        offset += len(group)
    assert objective._training_losses is None and objective.completed == 1
    with pytest.raises(ValueError):
        objective.backward(loss)
