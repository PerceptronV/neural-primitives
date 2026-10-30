"""OOD selection preserves complete validation sets and deterministic tie policy."""

import copy
import json
from pathlib import Path

import pytest
import torch
from test_selection import tiny_data

from experiments.object_selection.model import SelectionConsumer, SelectionProducer
from language_regularisation.common.provenance import module_hash
from scripts.run_selection_grid3_discrete_grid import (
    OODTracker,
    better_ood,
    job_config,
    validate_spec,
)


def test_declared_grid_and_budget_cannot_drift():
    spec = json.loads(
        Path("configs/object_selection/grid3_discrete_5000_ood_grid_v1.json").read_text()
    )
    recipe = json.loads(Path(spec["recipe"]).read_text())
    validate_spec(spec, recipe)
    for changed in [dict(spec, seeds=[0]), dict(spec, cells=spec["cells"][:-1])]:
        with pytest.raises(ValueError, match="21 discrete"):
            validate_spec(changed, recipe)
    with pytest.raises(ValueError, match="5,000-update"):
        validate_spec(spec, dict(recipe, joint_updates=6400))
    cfg = job_config(recipe, spec["cells"][0], 2)
    assert cfg["seed"] == 2 and cfg["generator_seeds"] == [2]
    assert cfg["joint_updates"] == cfg["cycle_ramp_updates"] == 5000
    smoke = job_config(recipe, spec["cells"][-1], 0, smoke=True)
    assert smoke["joint_updates"] == smoke["cycle_ramp_updates"] == 8
    assert recipe["lr_schedule"]["warmup_updates"] == 600


def test_best_uses_accuracy_not_loss_and_keeps_earliest_tie():
    best = {"correct": 20, "records": 28, "cross_entropy": 2.0}
    assert better_ood(best, None)
    assert not better_ood(dict(best, cross_entropy=0.01), best)
    assert not better_ood(dict(best, correct=19, cross_entropy=0.01), best)
    assert better_ood(dict(best, correct=21, cross_entropy=100), best)
    with pytest.raises(ValueError, match="complete validation set"):
        better_ood(dict(best, records=27), best)


def test_tracker_saves_latest_and_earliest_best_without_changing_weights(tmp_path):
    _, data = tiny_data()
    p, c = SelectionProducer(), SelectionConsumer()
    p.train()
    c.eval()
    cfg = {"seed": 0, "slots": 3, "alphabet": 4, "joint_updates": 100}
    tracker = OODTracker(tmp_path, cfg, {}, data)
    before = module_hash(p), module_hash(c)
    rng = torch.get_rng_state().clone()
    tracker.observe(0, p, c, None)
    first = copy.deepcopy(tracker.best)
    tracker.observe(100, p, c, "snapshot-digest")
    assert tracker.best == first
    assert before == (module_hash(p), module_hash(c))
    assert torch.equal(rng, torch.get_rng_state())
    assert p.training and not c.training
    latest = torch.load(tmp_path / "latest.pt", weights_only=False)
    best = torch.load(tmp_path / "best-ood-accuracy.pt", weights_only=False)
    assert latest["training"]["selected_update"] == 100
    assert best["training"]["selected_update"] == 0
    assert best["producer_hash"] == latest["producer_hash"] == before[0]
    assert tracker.curve[-1]["test_ood"]["identity"]["records"] == len(data["test_ood"])
    with pytest.raises(ValueError, match="increase strictly"):
        tracker.observe(100, p, c, "snapshot-digest")
