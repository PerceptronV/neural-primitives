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


@pytest.mark.parametrize("estimator", ["softmax", "identity"])
def test_exact_higher_order_reaches_visual_producer(estimator):
    _, data = tiny_data()
    p = SelectionProducer(estimator=estimator)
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


def test_identity_estimator_preserves_hard_forward_and_bypasses_saturation():
    from experiments.object_selection.run import producer

    cfg = {"slots": 3, "alphabet": 4}
    soft = producer("learned", cfg, 17, "cpu")
    identity = producer("learned", {**cfg, "estimator": "identity"}, 17, "cpu")
    assert all(torch.equal(v, identity.state_dict()[k]) for k, v in soft.state_dict().items())
    batch = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
    weights = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    for p in (soft, identity):
        with torch.no_grad():
            p.head.weight.zero_()
            p.head.bias.copy_(torch.tensor([-1e8, 0.0, 10.0, 1e8]).repeat(3))
    z_soft, z_identity = soft(batch).validate(hard=True), identity(batch).validate(hard=True)
    assert torch.equal(z_soft.values, z_identity.values)
    c = SelectionConsumer()
    candidates = batch[:, None].expand(-1, 4, -1, -1, -1)
    assert torch.equal(c(candidates, z_soft), c(candidates, z_identity))
    (z_soft.values * weights).sum().backward()
    (z_identity.values * weights).sum().backward()
    assert torch.equal(identity.head.bias.grad, 2 * weights.flatten())
    assert torch.count_nonzero(soft.head.bias.grad) == 0
    with pytest.raises(ValueError, match="Unknown"):
        SelectionProducer(estimator="typo")


def test_gradient_probe_does_not_change_updates_and_retains_validation(tmp_path):
    import json

    import numpy as np

    from experiments.object_selection.continue_training import train_more
    from experiments.object_selection.estimator_comparison import GradientProbe, validate
    from language_regularisation.training.core import concatenate_records

    _, data = tiny_data()
    pool = concatenate_records(data["train_fit"], data["train_outer_query"], partition="train_fit")
    p, c = SelectionProducer(estimator="identity"), SelectionConsumer()
    reference_p, reference_c = copy.deepcopy(p), copy.deepcopy(c)
    cfg = {"batch_size": 2, "learning_rate": 0.001}
    settings = {
        "additional_updates": 2,
        "seed": 11,
        "save_interval": 1,
        "diagnostic_interval": 1,
        "optimiser_initialisation": "fresh Adam",
    }
    first, second = tmp_path / "probed", tmp_path / "plain"
    first.mkdir()
    second.mkdir()
    train_more(
        p,
        c,
        pool,
        cfg,
        settings,
        "cpu",
        first,
        {},
        {"updates": 0},
        diagnostic_callback=GradientProbe(pool.batch([0, 1])),
    )
    train_more(reference_p, reference_c, pool, cfg, settings, "cpu", second, {}, {"updates": 0})
    for actual, expected in ((p, reference_p), (c, reference_c)):
        assert all(torch.equal(v, expected.state_dict()[k]) for k, v in actual.state_dict().items())
    trace = json.loads((first / "training-code-usage.json").read_text())
    for row in trace:
        diagnostic = row["gradient_diagnostic"]
        assert diagnostic["chain_rule_max_abs_error"] == 0
        assert diagnostic["all_gradients_finite"]
        assert diagnostic["logit_gradient_l2"] == diagnostic["upstream_code_gradient_l2"]
    report = validate(p, c, data["val_id"], first, "cpu")
    trials = np.load(first / "validation-trials.npz")
    assert len(trials["target"]) == len(data["val_id"])
    for name in ("identity", "no_code"):
        assert np.array_equal(
            trials[f"{name}_correct"], trials[f"{name}_predicted"] == trials["target"]
        )
        assert report[name]["correct"] == int(trials[f"{name}_correct"].sum())
    with pytest.raises(ValueError, match="ID validation only"):
        validate(p, c, data["test_ood"], first, "cpu")


def test_warmup_cosine_update_boundaries_and_constant_compatibility():
    from itertools import pairwise

    from experiments.object_selection.continue_training import update_learning_rate

    cfg = {
        "learning_rate": 0.001,
        "lr_schedule": {"name": "warmup_cosine", "warmup_updates": 600, "final_ratio": 0.1},
    }
    rates = [update_learning_rate(cfg, step, 6000) for step in range(1, 6001)]
    assert rates[0] == pytest.approx(0.001 / 600)
    assert rates[599] == 0.001
    assert rates[-1] == pytest.approx(0.0001)
    assert all(a < b for a, b in pairwise(rates[:600]))
    assert all(a > b for a, b in pairwise(rates[599:]))
    assert update_learning_rate({"learning_rate": 0.001}, 6000, 6000) == 0.001
    with pytest.raises(ValueError, match="inside"):
        update_learning_rate(cfg, 0, 6000)
    with pytest.raises(ValueError, match="bounds"):
        update_learning_rate(cfg, 1, 600)
    with pytest.raises(ValueError, match="Unknown"):
        update_learning_rate({**cfg, "lr_schedule": {"name": "typo"}}, 1, 6000)


def test_scheduled_training_applies_and_recovers_actual_rates(tmp_path):
    import json

    from experiments.object_selection.continue_training import train_more, update_learning_rate
    from language_regularisation.training.core import concatenate_records

    _, data = tiny_data()
    pool = concatenate_records(data["train_fit"], data["train_outer_query"], partition="train_fit")
    cfg = {
        "batch_size": 2,
        "learning_rate": 0.001,
        "lr_schedule": {"name": "warmup_cosine", "warmup_updates": 2, "final_ratio": 0.1},
    }
    settings = {
        "additional_updates": 4,
        "seed": 11,
        "save_interval": 1,
        "diagnostic_interval": 1,
        "optimiser_initialisation": "fresh Adam",
    }
    train_more(
        SelectionProducer(),
        SelectionConsumer(),
        pool,
        cfg,
        settings,
        "cpu",
        tmp_path,
        {},
        {"updates": 0},
    )
    trace = json.loads((tmp_path / "training-code-usage.json").read_text())
    assert [r["learning_rate"] for r in trace[1:]] == [
        update_learning_rate(cfg, i, 4) for i in range(1, 5)
    ]
    recovery = torch.load(tmp_path / "recovery.pt", weights_only=False)
    assert recovery["optimiser"]["param_groups"][0]["lr"] == pytest.approx(0.0001)
    assert recovery["learning_rate_schedule"]["completed_updates"] == 4
    assert recovery["learning_rate_schedule"]["next_learning_rate"] is None
    assert recovery["learning_rate_schedule"]["configuration"] == cfg["lr_schedule"]


def test_gumbel_hard_messages_gradients_rng_and_deterministic_evaluation():
    from torch import nn

    p = SelectionProducer()
    p.vision, p.head = nn.Identity(), nn.Identity()
    p.exploration_scale = 1.0
    p.exploration_generator = torch.Generator().manual_seed(123)
    scores = torch.zeros(128, 12, requires_grad=True)
    reference_rng = torch.Generator().manual_seed(123)
    uniform = torch.rand((128, 3, 4), generator=reference_rng).clamp(
        torch.finfo(torch.float32).eps, 1 - torch.finfo(torch.float32).eps
    )
    probabilities = (-(-uniform.log()).log()).softmax(-1)
    weights = torch.arange(4, dtype=torch.float32).expand(128, 3, 4)
    z = p(scores).validate(hard=True)
    assert torch.equal(z.ids, probabilities.argmax(-1))
    assert z.ids.unique().numel() == 4
    (z.values * weights).sum().backward()
    expected = probabilities * (weights - (weights * probabilities).sum(-1, keepdim=True))
    torch.testing.assert_close(scores.grad.reshape_as(expected), expected)
    rng_after = p.exploration_generator.get_state().clone()
    p.eval()
    assert torch.count_nonzero(p(scores).ids) == 0
    assert torch.equal(rng_after, p.exploration_generator.get_state())
    p.train()
    p.exploration_scale = 0
    assert torch.count_nonzero(p(scores).ids) == 0
    assert torch.equal(rng_after, p.exploration_generator.get_state())


def test_gumbel_schedule_consolidates_and_rejects_invalid_bounds():
    from experiments.object_selection.continue_training import exploration_scale

    cfg = {"exploration": {"name": "annealed_gumbel", "initial_scale": 1.0, "anneal_updates": 9000}}
    assert exploration_scale(cfg, 1, 12000) == 1
    assert 0 < exploration_scale(cfg, 4500, 12000) < 1
    assert exploration_scale(cfg, 9000, 12000) == exploration_scale(cfg, 12000, 12000) == 0
    assert exploration_scale({}, 1, 12000) == 0
    with pytest.raises(ValueError, match="schedule"):
        exploration_scale(cfg, 1, 9000)


@pytest.mark.parametrize(
    "family,normalisation",
    [("gumbel", None), ("gumbel", "slot_layernorm"), ("gaussian", "slot_layernorm")],
)
def test_exploration_recovery_and_probes_do_not_change_sampling_updates(
    tmp_path, family, normalisation
):
    from experiments.object_selection.continue_training import train_more
    from experiments.object_selection.estimator_comparison import GradientProbe
    from language_regularisation.training.core import concatenate_records

    _, data = tiny_data()
    pool = concatenate_records(data["train_fit"], data["train_outer_query"], partition="train_fit")
    p, c = SelectionProducer(score_normalisation=normalisation), SelectionConsumer()
    reference_p, reference_c = copy.deepcopy(p), copy.deepcopy(c)
    cfg = {
        "batch_size": 2,
        "learning_rate": 0.001,
        "exploration": {"name": f"annealed_{family}", "initial_scale": 1.0, "anneal_updates": 3},
    }
    settings = {
        "additional_updates": 4,
        "seed": 11,
        "save_interval": 1,
        "diagnostic_interval": 1,
        "optimiser_initialisation": "fresh Adam",
    }
    for name, prod, cons, callback in (
        ("probed", p, c, GradientProbe(pool.batch([0, 1]))),
        ("plain", reference_p, reference_c, None),
    ):
        out = tmp_path / name
        out.mkdir()
        train_more(
            prod,
            cons,
            pool,
            cfg,
            settings,
            "cpu",
            out,
            {},
            {"updates": 0},
            diagnostic_callback=callback,
        )
    for actual, expected in ((p, reference_p), (c, reference_c)):
        assert all(torch.equal(v, expected.state_dict()[k]) for k, v in actual.state_dict().items())
    recovery = torch.load(tmp_path / "probed" / "recovery.pt", weights_only=False)
    assert recovery["exploration"]["completed_updates"] == 4
    assert recovery["exploration"]["scale"] == 0
    assert recovery["exploration"]["family"] == family
    assert torch.equal(recovery["exploration"]["rng_state"], p.exploration_generator.get_state())
    clone = torch.Generator()
    clone.set_state(recovery["exploration"]["rng_state"])
    assert torch.equal(
        torch.rand(10, generator=clone), torch.rand(10, generator=p.exploration_generator)
    )
    assert torch.equal(
        reference_p.exploration_generator.get_state(), recovery["exploration"]["rng_state"]
    )


def test_exploration_queue_requires_all_three_longer_runs_perfect_to_skip():
    from scripts.run_selection_exploration import should_explore

    rows = [
        {"condition": c, "seed": s, "records": 1120, "correct": 1120}
        for s in range(3)
        for c in ("schedule_6k", "schedule_12k")
    ]
    assert not should_explore(rows)
    rows[-1]["correct"] = 1119
    assert should_explore(rows)
    with pytest.raises(ValueError, match="Incomplete"):
        should_explore(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        should_explore(rows + [rows[0]])


def test_normalised_scores_preserve_winners_and_probe_raw_gradients():
    from experiments.object_selection.estimator_comparison import GradientProbe
    from experiments.object_selection.run import producer

    cfg = {"slots": 3, "alphabet": 4, "score_normalisation": "slot_layernorm"}
    p = producer("learned", cfg, 9, "cpu")
    reference = producer("learned", {"slots": 3, "alphabet": 4}, 9, "cpu")
    assert all(torch.equal(t, reference.state_dict()[k]) for k, t in p.state_dict().items())
    scores = torch.tensor([[-1e6, 0, 1, 1e6], [0, 0, 0, 0]], dtype=torch.float32)
    transformed = p.score_transform(scores)
    assert torch.isfinite(transformed).all()
    assert transformed.abs().max() <= 3**0.5 + 1e-6
    assert torch.equal(transformed.argmax(-1), scores.argmax(-1))
    _, data = tiny_data()
    batch = data["train_fit"].batch([0, 1])
    assert torch.equal(p(batch["goal"]).ids, reference(batch["goal"]).ids)
    result = GradientProbe(batch)(0, p, SelectionConsumer())
    assert result["all_gradients_finite"]
    assert result["chain_rule_max_abs_error"] < 1e-6
    assert result["raw_logit_gradient_l2"] > 0
    assert result["logit_gradient_l2"] > 0
    assert result["score_normalisation"] == "slot_layernorm"
    with pytest.raises(ValueError, match="normalisation"):
        SelectionProducer(score_normalisation="unknown")


def test_gaussian_normalised_hard_channel_and_full_surrogate_gradient():
    import math

    from torch import nn
    from torch.nn import functional as F

    p = SelectionProducer(score_normalisation="slot_layernorm").double()
    p.vision, p.head = nn.Identity(), nn.Identity()
    p.exploration_family, p.exploration_scale = "gaussian", 0.7
    p.exploration_generator = torch.Generator().manual_seed(1234)
    reference_rng = torch.Generator().manual_seed(1234)
    scores = torch.linspace(-2, 3, 48, dtype=torch.float64).reshape(4, 12).requires_grad_()
    reference = scores.detach().clone().requires_grad_()
    noise = torch.randn((4, 3, 4), generator=reference_rng, dtype=torch.float64) * (
        math.pi / math.sqrt(6)
    )
    probabilities = (
        F.layer_norm(reference.reshape(4, 3, 4), (4,), eps=1e-4) + 0.7 * noise
    ).softmax(-1)
    weights = torch.arange(4, dtype=torch.float64).expand(4, 3, 4)
    expected = torch.autograd.grad((probabilities * weights).sum(), reference)[0]
    program = p(scores).validate(hard=True)
    assert torch.equal(program.ids, probabilities.argmax(-1))
    actual = torch.autograd.grad((program.values * weights).sum(), scores)[0]
    torch.testing.assert_close(actual, expected)
    rng_after = p.exploration_generator.get_state().clone()
    p.eval()
    assert torch.equal(p(scores).ids, scores.reshape(4, 3, 4).argmax(-1))
    assert torch.equal(rng_after, p.exploration_generator.get_state())


@pytest.mark.parametrize("scale", [0.1, 0.5, 1.0])
def test_normalised_score_scale_hard_values_and_full_gradient(scale):
    from torch import nn
    from torch.nn import functional as F

    from experiments.object_selection.estimator_comparison import GradientProbe
    from experiments.object_selection.run import producer

    cfg = {"slots": 3, "alphabet": 4, "score_normalisation": "slot_layernorm"}
    p = producer("learned", {**cfg, "score_scale": scale}, 9, "cpu")
    reference = producer("learned", cfg, 9, "cpu")
    assert all(torch.equal(t, reference.state_dict()[k]) for k, t in p.state_dict().items())
    _, data = tiny_data()
    batch = data["train_fit"].batch([0, 1])
    assert torch.equal(p(batch["goal"]).ids, reference(batch["goal"]).ids)
    result = GradientProbe(batch)(0, p, SelectionConsumer())
    assert result["score_scale"] == scale
    assert result["chain_rule_max_abs_error"] < 1e-6
    assert result["raw_logit_gradient_l2"] > 0
    assert result["logit_abs_max"] <= scale * 3**0.5 + 1e-6
    assert 0.25 <= result["softmax_mean_max_probability"] <= 1
    assert 0 <= result["softmax_mean_entropy_bits"] <= 2.000001

    p = p.double()
    p.vision, p.head = nn.Identity(), nn.Identity()
    scores = torch.tensor(
        [[-4, 0, 1, 3, 2, 2, 2, 2, 0, -2, 5, 1]], dtype=torch.float64, requires_grad=True
    )
    target = scores.detach().clone().requires_grad_()
    normalised = F.layer_norm(target.reshape(1, 3, 4), (4,), eps=1e-4)
    scaled = normalised * scale
    torch.testing.assert_close(p.score_transform(target.reshape(1, 3, 4)), scaled, rtol=0, atol=0)
    probabilities = scaled.softmax(-1)
    weights = torch.tensor([1.3, -0.8, 0.1, 2.2], dtype=torch.float64).expand(1, 3, 4)
    expected = torch.autograd.grad((probabilities * weights).sum(), target)[0]
    program = p(scores).validate(hard=True)
    assert torch.equal(program.ids, scores.reshape(1, 3, 4).argmax(-1))
    actual = torch.autograd.grad((program.values * weights).sum(), scores)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)


def test_score_scale_rejects_invalid_values():
    for scale in [0, -0.5, float("nan"), float("inf"), "0.5"]:
        with pytest.raises(ValueError, match="scale"):
            SelectionProducer(score_normalisation="slot_layernorm", score_scale=scale)
    with pytest.raises(ValueError, match="normalisation"):
        SelectionProducer(score_scale=0.5)
