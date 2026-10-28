import copy

import pytest
import torch

from experiments.object_selection.warm_cycle import (
    calibrated_weight,
    ramp_weight,
    verify_parent_states,
)


def test_ramp_and_gradient_calibration():
    assert ramp_weight(1, 0.01, 1000) == 0
    assert ramp_weight(1000, 0.01, 1000) == 0.01
    assert ramp_weight(2000, 0.01, 1000) == 0.01
    assert ramp_weight(500, 0.01, 1000) == pytest.approx(0.01 * 499 / 999)
    assert calibrated_weight([1, 1], [[100, 100], [50, 50]], 0.01, 0.25) == 0.0025
    assert calibrated_weight([10, 10], [[1, 1], [2, 2]], 0.01, 0.25) == 0.01
    assert calibrated_weight([3, 4], [[30, 40]], 1.0, 0.25) == pytest.approx(0.025)


def test_invalid_calibration_and_ramp():
    for task, aux in [
        ([], [[]]),
        ([0], [[1]]),
        ([1], [[0]]),
        ([1], [[1, 2]]),
        ([float("nan")], [[1]]),
        ([1], [[-1]]),
    ]:
        with pytest.raises(ValueError):
            calibrated_weight(task, aux, 0.01, 0.25)
    for step, maximum, length in [(0, 0.01, 10), (1, 0, 10), (1, 0.01, 1), (1, float("inf"), 10)]:
        with pytest.raises(ValueError):
            ramp_weight(step, maximum, length)


def test_inherited_state_rejects_weights_age_and_architecture_changes():
    cfg = {
        "inherited_updates": 24000,
        "slots": 16,
        "alphabet": 8,
        "batch_size": 128,
        "seed": 0,
        "score_normalisation": "slot_layernorm",
        "score_scale": 1.0,
        "estimator": "softmax",
    }
    saved = {
        "condition": "learned",
        "training": {"selected_update": 24000},
        "config": cfg.copy(),
        "producer": {"w": torch.ones(2)},
        "consumer": {"w": torch.zeros(2)},
    }
    rec = {
        "total_update": 24000,
        "producer": {"w": torch.ones(2)},
        "consumer": {"w": torch.zeros(2)},
        "optimiser": {"state": {0: {"step": torch.tensor(24000.0)}}},
    }
    verify_parent_states(saved, rec, cfg)
    bad = copy.deepcopy(rec)
    bad["producer"]["w"][0] = 2
    with pytest.raises(ValueError):
        verify_parent_states(saved, bad, cfg)
    bad = copy.deepcopy(rec)
    bad["optimiser"]["state"][0]["step"] = 1
    with pytest.raises(ValueError):
        verify_parent_states(saved, bad, cfg)
    with pytest.raises(ValueError):
        verify_parent_states(saved, rec, {**cfg, "alphabet": 4})


def test_mean_loss_calibration_is_ratio_of_means_without_cap():
    from experiments.object_selection.warm_cycle import loss_calibrated_weight

    assert loss_calibrated_weight([1, 3], [2, 6], 0.5) == 0.25
    assert loss_calibrated_weight([100, 100], [1, 1], 0.5) == 50
    for task, cycle, ratio in [([], [], 0.5), ([0], [1], 0.5),
                               ([1], [0], 0.5), ([1], [1, 2], 0.5),
                               ([float("nan")], [1], 0.5), ([1], [1], 0)]:
        with pytest.raises(ValueError):
            loss_calibrated_weight(task, cycle, ratio)


def test_positive_ramp_never_clips_loss_and_preserves_gradients():
    from experiments.object_selection.warm_cycle import RampedCycleObjective

    objective = RampedCycleObjective("expected", 0.1, 3, initial_fraction=0.01)
    task = torch.tensor(0.001, requires_grad=True)
    cycle = torch.tensor(2.0, requires_grad=True)
    objective.components = lambda *args: (task, cycle)
    for expected in [0.001, 0.0505, 0.1, 0.1]:
        loss = objective(None, None, None, None)
        assert objective.weight == pytest.approx(expected)
        assert float(loss.detach()) == pytest.approx(0.001 + 2 * expected)
        gt, gc = torch.autograd.grad(loss, [task, cycle])
        assert float(gt) == 1
        assert float(gc) == pytest.approx(expected)
    assert objective.history[-1]["weighted_cycle_to_task_ratio"] > 0.5
    assert len(objective.history) == 4
    for fraction in [-1, 1.1, float("nan")]:
        with pytest.raises(ValueError):
            RampedCycleObjective("expected", 0.1, 3, fraction)
