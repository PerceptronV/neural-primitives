"""Information-boundary and scientific-protocol guards for the separate selection task."""

import copy

import pytest
import torch

from experiments.object_selection.data import SelectionRecords, declare, validate_declaration
from experiments.object_selection.model import (
    SelectionAdapter,
    SelectionConsumer,
    SelectionProducer,
)
from language_regularisation.training.acquisition import acquire
from language_regularisation.training.core import TrainConfig
from language_regularisation.training.meta import meta_objective


def tiny_data():
    manifest = declare(22, (1,) * 5, (4,) * 5)
    bank = torch.randint(0, 256, (len(manifest["images"]), 3, 32, 32), dtype=torch.uint8)
    return manifest, {
        split: SelectionRecords(bank, rows, split) for split, rows in manifest["splits"].items()
    }


def test_declared_partitions_roles_hard_negatives_and_position_balance():
    m = declare(22, (1,) * 5, (4,) * 5)
    assert list(m["splits"])[:2] == ["test_id", "test_ood"]
    for rows in m["splits"].values():
        positions = [r["target"] for r in rows]
        assert len({positions.count(i) for i in range(4)}) == 1
        for row in rows:
            goal = m["images"][row["goal"]]
            assert "/goal/" in goal["id"]
            assert (
                sum(m["images"][i]["category"] == goal["category"] for i in row["candidates"]) == 1
            )
            for i in row["candidates"]:
                assert "/candidate/" in m["images"][i]["id"]
                assert (
                    sum(a != b for a, b in zip(goal["category"], m["images"][i]["category"])) <= 1
                )
    bad = copy.deepcopy(m)
    bad["splits"]["train_fit"][0]["goal"] = m["splits"]["test_id"][0]["goal"]
    with pytest.raises(ValueError, match="partition"):
        validate_declaration(bad)
    bad = copy.deepcopy(m)
    row = bad["splits"]["train_fit"][0]
    row["target"] = (row["target"] + 1) % 4
    with pytest.raises(ValueError, match="unique exact match"):
        validate_declaration(bad)


@pytest.mark.parametrize("condition", ["learned", "direct", "continuous"])
def test_nonoracle_cannot_read_labels_or_targets(condition):
    _, data = tiny_data()
    batch = data["train_fit"].batch(range(4))
    p, c, a = (
        SelectionProducer(condition),
        SelectionConsumer(condition),
        SelectionAdapter(condition),
    )
    with torch.no_grad():
        z = a.produce(p, batch).validate(hard=True)
        logits = a.predict(c, batch, z)
        other = {
            **batch,
            "factors": (batch["factors"] + 1) % 4,
            "target": (batch["target"] + 1) % 4,
        }
        assert torch.equal(z.values, a.produce(p, other).values)
        assert torch.equal(logits, a.predict(c, other, a.produce(p, other)))
        permutation = torch.tensor([2, 0, 3, 1])
        permuted = {**batch, "candidates": batch["candidates"][:, permutation]}
        assert torch.allclose(logits[:, permutation], a.predict(c, permuted, z), atol=1e-7)


def test_full_replacement_and_fixed_producer():
    _, data = tiny_data()
    p = SelectionProducer()
    before = copy.deepcopy(p.state_dict())
    config = TrainConfig(updates=1, batch_size=2, checkpoints=(0, 1), query_batch_size=224)
    result = acquire(
        p, SelectionConsumer, SelectionAdapter(), data["train_fit"], data["val_id"], config, seed=17
    )
    assert all(torch.equal(v, p.state_dict()[k]) for k, v in before.items())
    assert result.curve[0]["updates"] == 0 and result.costs["consumer_updates"] == 1
    assert {id(x) for x in p.parameters()}.isdisjoint(id(x) for x in result.consumer.parameters())


def test_exact_higher_order_reaches_visual_producer():
    _, data = tiny_data()
    p = SelectionProducer()
    config = TrainConfig(updates=2, batch_size=2, checkpoints=(1, 2), query_batch_size=2)
    loss, log = meta_objective(
        p,
        SelectionConsumer,
        SelectionAdapter(),
        data["train_fit"],
        data["train_outer_query"].subset([0, 1]),
        config,
        seeds=(31, 32),
        backward=True,
    )
    assert torch.isfinite(loss)
    assert log["consumer_updates"] == 4
    assert p.vision.net[0].weight.grad is not None
    assert torch.isfinite(p.vision.net[0].weight.grad).all()
    assert p.vision.net[0].weight.grad.abs().sum() > 0


def test_canonical_label_does_not_count_permutations_as_new_examples():
    _, data = tiny_data()
    record = data["train_fit"].rows[0]
    other = {
        **record,
        "id": record["id"] + "/permuted",
        "candidates": record["candidates"][::-1],
        "target": 3 - record["target"],
    }
    records = SelectionRecords(data["train_fit"].bank, [record, other], "train_fit")
    assert records.example_ids[0] == records.example_ids[1]


def test_acquisition_runner_retains_all_trials(tmp_path):
    import json

    import numpy as np

    from experiments.object_selection.run import acquisition_curves

    _, data = tiny_data()
    cfg = {
        "acquisition_updates": 1,
        "acquisition_checkpoints": [0, 1],
        "batch_size": 2,
        "learning_rate": 0.001,
        "slots": 3,
        "alphabet": 4,
    }
    output = tmp_path / "acquisition"
    rows = acquisition_curves(
        output, cfg, SelectionProducer(), "learned", data, [777], 17, "cpu", final=True
    )
    ids = json.loads((output / "evaluation-records.json").read_text())["record_ids"]
    assert len(ids) == len(data["test_id"]) + len(data["test_ood"])
    for step in (0, 1):
        outcomes = np.load(output / f"consumer-777-step-{step}.npz")
        assert len(outcomes["correct"]) == len(ids)
        assert np.array_equal(outcomes["correct"], outcomes["predicted"] == outcomes["target"])
        count = len(data["test_id"])
        assert rows[0]["curve"][step]["exact_accuracy"] == pytest.approx(
            outcomes["correct"][:count].mean()
        )


def test_continuation_matches_task_only_updates_and_saves_adam(tmp_path):
    from experiments.object_selection.continue_training import train_more
    from language_regularisation.training.core import concatenate_records
    from language_regularisation.training.regimes import ordinary_training

    _, data = tiny_data()
    p, c = SelectionProducer(), SelectionConsumer()
    p_reference, c_reference = copy.deepcopy(p), copy.deepcopy(c)
    cfg = {"batch_size": 2, "learning_rate": 0.001}
    settings = {
        "additional_updates": 2,
        "seed": 11,
        "save_interval": 1,
        "diagnostic_interval": 1,
        "optimiser_initialisation": "fresh Adam",
    }
    pool = concatenate_records(data["train_fit"], data["train_outer_query"], partition="train_fit")
    costs = train_more(p, c, pool, cfg, settings, "cpu", tmp_path, {}, {"updates": 6000})
    tc = TrainConfig(
        updates=2,
        batch_size=2,
        learning_rate=0.001,
        gradient_clip=1,
        checkpoints=(2,),
        query_batch_size=224,
    )
    c_reference, _ = ordinary_training(
        p_reference,
        c_reference,
        SelectionConsumer,
        SelectionAdapter(),
        data["train_fit"],
        data["train_outer_query"],
        data["val_id"],
        tc,
        seed=11,
        selection_interval=2,
    )
    for actual, expected in ((p, p_reference), (c, c_reference)):
        assert all(torch.equal(v, expected.state_dict()[k]) for k, v in actual.state_dict().items())
    recovery = torch.load(tmp_path / "recovery.pt", weights_only=False)
    assert recovery["total_update"] == costs["total_updates"] == 6002
    assert recovery["optimiser"]["state"]
    assert all(int(v["step"]) == 2 for v in recovery["optimiser"]["state"].values())
    assert len(recovery["code_trace"]) == 3
    assert recovery["schedule"]["offset"] == 4


def test_continuation_rejects_changed_data_and_parent_source(tmp_path):
    from experiments.object_selection.continue_training import verify_parent
    from experiments.object_selection.data import digest

    (tmp_path / "complete.json").write_text("{}")
    saved = {
        "condition": "learned",
        "consumer": {},
        "binding": {"dataset_complete_sha256": "bad", "sources": {}},
        "training": {"selected_update": 6000},
        "config": {"joint_updates": 6000},
    }
    with pytest.raises(ValueError, match="dataset"):
        verify_parent(saved, tmp_path)
    saved["binding"]["dataset_complete_sha256"] = digest(tmp_path / "complete.json")
    saved["binding"]["sources"] = {"experiments/object_selection/model.py": "bad"}
    with pytest.raises(ValueError, match="source changed"):
        verify_parent(saved, tmp_path)


def test_single_factor_negatives_admit_four_code_solution():
    # Occupying all64 codes is not necessary: a modulo4 factor checksum colours
    # every single-factor edge differently, including the held-out ontology.
    from itertools import product

    for target in product(range(4), repeat=3):
        target_code = sum(target) % 4
        for axis in range(3):
            for alternative in range(4):
                if alternative != target[axis]:
                    distractor = list(target)
                    distractor[axis] = alternative
                    assert sum(distractor) % 4 != target_code
