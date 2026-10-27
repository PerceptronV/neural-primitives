import pytest
import torch
from torch.nn import functional as F

from experiments.object_selection.cycle_consistency import CycleObjective, cycle_cross_entropy
from experiments.object_selection.model import SelectionConsumer, SelectionProducer


def test_expected_cycle_gradient_and_detached_goal():
    torch.manual_seed(81)
    scores = torch.randn(2, 3, 4, 5, dtype=torch.double, requires_grad=True)
    goal = F.one_hot(torch.randint(5, (2, 4)), 5).double().requires_grad_()
    choice = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
    loss = cycle_cross_entropy(scores, goal, selection_logits=choice)
    per = -(goal.detach()[:, None] * scores.log_softmax(-1)).sum(-1).mean(-1)
    weights = choice.softmax(-1)
    expected = (weights * (per - (weights * per).sum(-1, keepdim=True))) / 2
    gs, gg, gq = torch.autograd.grad(loss, [scores, goal, choice], allow_unused=True)
    assert gg is None
    assert gs.isfinite().all() and gs.norm() > 0
    assert torch.allclose(gq, expected)
    assert torch.autograd.gradcheck(
        lambda s, q: cycle_cross_entropy(s, goal, selection_logits=q), (scores, choice)
    )


def test_correct_cycle_only_trains_selected_candidate_and_averages_slots():
    scores = torch.randn(2, 3, 4, 5, requires_grad=True)
    ids = torch.randint(5, (2, 4))
    goal = F.one_hot(ids, 5).float()
    target = torch.tensor([2, 0])
    loss = cycle_cross_entropy(scores, goal, target=target)
    assert torch.allclose(
        loss, F.cross_entropy(scores[torch.arange(2), target].flatten(0, 1), ids.flatten())
    )
    loss.backward()
    for b in range(2):
        for j in range(3):
            assert (scores.grad[b, j].norm() > 0).item() == (j == target[b]).item()


@pytest.mark.parametrize("mode", ["expected", "correct"])
def test_real_model_auxiliary_gradients_without_factor_labels(mode):
    torch.manual_seed(87)
    p = SelectionProducer(slots=3, alphabet=4, score_normalisation="slot_layernorm")
    c = SelectionConsumer(slots=3, alphabet=4)
    batch = {
        "goal": torch.randint(256, (2, 3, 32, 32), dtype=torch.uint8),
        "candidates": torch.randint(256, (2, 3, 3, 32, 32), dtype=torch.uint8),
        "target": torch.tensor([0, 2]),
    }
    z = p(batch["goal"]).validate(hard=True)
    prediction = c(batch["candidates"], z)
    objective = CycleObjective(mode, 0.1)
    task, aux = objective.components(p, z, prediction, batch)
    grads = torch.autograd.grad(
        aux, [p.head.weight, c.score[-1].weight], allow_unused=True, retain_graph=True
    )
    assert grads[0].isfinite().all() and grads[0].norm() > 0
    assert (grads[1] is None) == (mode == "correct")
    if grads[1] is not None:
        assert grads[1].isfinite().all() and grads[1].norm() > 0
    assert torch.allclose(objective(p, z, prediction, batch), task + 0.1 * aux)


def test_cycle_rejects_ambiguous_or_invalid_configuration():
    logits = torch.zeros(2, 3, 4, 5)
    goal = torch.zeros(2, 4, 5)
    with pytest.raises(ValueError):
        cycle_cross_entropy(logits, goal)
    with pytest.raises(ValueError):
        cycle_cross_entropy(logits, goal, torch.zeros(2, 3), torch.zeros(2, dtype=torch.long))
    for weight in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            CycleObjective("expected", weight)
