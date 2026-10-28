import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.object_selection.contrastive_cycle import RampedContrastiveCycleObjective
from experiments.object_selection.model import SelectionConsumer, SelectionProducer
from scripts.run_selection_fresh_cycle_grid import (
    aggregate_jobs,
    initial_identity,
    job_config,
    validate_spec,
)


def declared():
    spec = json.loads(
        Path("configs/object_selection/fresh_ramped_contrastive_grid.json").read_text()
    )
    return spec, json.loads(Path(spec["recipe"]).read_text())


def test_grid_is_complete_fresh_and_seeds_change_both_models_and_sampler():
    spec, recipe = declared()
    validate_spec(spec, recipe)
    assert len(spec["cells"]) * len(spec["seeds"]) * 2 == 126
    cell = next(c for c in spec["cells"] if (c["slots"], c["alphabet"]) == (3, 4))
    configs = [job_config(recipe, cell, s, smoke=True) for s in spec["seeds"]]
    identities = [initial_identity(c) for c in configs]
    for key in ["producer_hash", "consumer_hash", "order_seed"]:
        assert len({x[key] for x in identities}) == 3
    assert initial_identity(configs[1]) == identities[1]
    assert all(
        c["seed"] == s
        and c["joint_updates"] == c["cycle_ramp_updates"] == 8
        and c["inherited_updates"] == 0
        for s, c in zip(spec["seeds"], configs)
    )
    bad = copy.deepcopy(spec)
    bad["cells"].append(bad["cells"][0])
    with pytest.raises(ValueError):
        validate_spec(bad, recipe)
    bad = copy.deepcopy(spec)
    bad["seeds"] = [0, 0, 0]
    with pytest.raises(ValueError):
        validate_spec(bad, recipe)
    with pytest.raises(ValueError):
        validate_spec(spec, {**recipe, "resume_from": "old.pt"})


def test_joint_ramp_endpoints_and_diagnostics_do_not_advance_schedule():
    torch.manual_seed(93)
    p = SelectionProducer(slots=3, alphabet=4, score_normalisation="slot_layernorm")
    c = SelectionConsumer(slots=3, alphabet=4)
    obj = RampedContrastiveCycleObjective(0.1, 0.1, p, c, 0.5, 3, 0.01)
    batch = {
        "goal": torch.randint(256, (2, 3, 32, 32), dtype=torch.uint8),
        "candidates": torch.randint(256, (2, 3, 3, 32, 32), dtype=torch.uint8),
        "target": torch.tensor([0, 2]),
    }
    for step, weight in enumerate([0.001, 0.0505, 0.1, 0.1], 1):
        z = p(batch["goal"])
        pred = c(batch["candidates"], z)
        task, aux = obj.components(p, z, pred, batch)
        assert obj.completed == step - 1
        loss = obj(p, z, pred, batch)
        torch.testing.assert_close(loss, task + weight * aux)
        assert obj.weight == pytest.approx(weight)
        assert obj.last["contrastive_weight"] == obj.last["cycle_weight"] == obj.weight
        obj.backward(loss)
        for d in obj.last["cycle_gradient_clipping"].values():
            assert d["weighted_cycle_gradient_l2_after_clip"] <= 0.5 * d["task_gradient_l2"] + 1e-12
    assert len(obj.history) == 4
    for bad in [0, -0.1, 1.1, float("nan")]:
        with pytest.raises(ValueError):
            RampedContrastiveCycleObjective(0.1, 0.1, p, c, 0.5, 3, bad)


def test_grid_aggregation_pairs_seeds_and_marks_missing_failed_results():
    jobs = [{"label": f"s{s}", "slots": 3, "alphabet": 4, "seed": s} for s in range(3)]
    results = {}
    for seed, base, aux in [(0, 0.2, 0.4), (1, 0.8, 0.6)]:
        results[f"s{seed}"] = {
            "seed": seed,
            **{
                m: {split: {"accuracy": v} for split in ["val_id", "test_ood"]}
                for m, v in [("baseline", base), ("expected", aux)]
            },
        }
    row = aggregate_jobs(jobs, results, {"s2": {"error": "retained"}})[0]
    assert not row["complete"] and row["failed_seeds"] == [2]
    assert row["completed_seeds"] == [0, 1] and row["planned_seeds"] == [0, 1, 2]
    assert row["expected"]["test_ood"]["mean"] == pytest.approx(0.5)
    assert row["expected"]["test_ood"]["sample_sd"] == pytest.approx(np.std([0.4, 0.6], ddof=1))
    assert row["paired_ood_delta_pp"]["mean"] == pytest.approx(0, abs=1e-12)
    assert row["paired_ood_delta_pp"]["sample_sd"] == pytest.approx(np.std([20, -20], ddof=1))
