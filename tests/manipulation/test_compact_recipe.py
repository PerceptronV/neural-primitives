"""Compact recipe channel, latent, temporal-alignment and higher-order guards."""

import numpy as np
import pytest
import torch

from language_regularisation.evaluation.manipulation.rollouts import (
    TemporalEnsembler,
    execution_settings,
)
from language_regularisation.models.manipulation.factory import build_manipulation_pair
from language_regularisation.training.core import TensorRecords, TrainConfig
from language_regularisation.training.meta import meta_objective


def configuration(condition="learned_exemplar"):
    return {
        "condition": condition,
        "regime": "joint",
        "model": {
            "architecture": "compact_cvae",
            "width": 32,
            "layers": 1,
            "heads": 4,
            "horizon": 3,
            "dropout": 0.0,
            "use_cvae": True,
        },
        "execution": {"execution_steps": 1, "temporal_decay": 0.1},
    }


def batch():
    return {
        "scene": torch.rand(2, 3, 128, 128),
        "exemplar": torch.rand(2, 3, 128, 128),
        "state": torch.randn(2, 7),
        "actions": torch.randn(2, 3, 7),
        "valid_mask": torch.tensor([[True, True, False], [True, False, False]]),
        "oracle_factors": torch.tensor([[0, 1, 2], [2, 1, 0]]),
    }


@pytest.mark.parametrize("condition", ["learned_exemplar", "direct_exemplar", "privileged_oracle"])
def test_compact_training_gradients_and_zero_latent_inference(condition):
    torch.manual_seed(91)
    pair = build_manipulation_pair(configuration(condition))
    b = batch()
    program = pair.adapter.produce(pair.producer, b)
    prediction = pair.adapter.predict(pair.consumer, b, program)
    assert isinstance(prediction, tuple) and prediction[0].shape == (2, 3, 7)
    pair.adapter.loss(prediction, b).backward()
    assert pair.consumer.posterior_stats.weight.grad.abs().sum() > 0
    if condition != "privileged_oracle":
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in pair.producer.parameters()
        )
    pair.consumer.eval()
    with torch.no_grad():
        first = pair.adapter.predict(pair.consumer, b, program)
        changed = {**b, "actions": torch.full_like(b["actions"], float("nan"))}
        second = pair.adapter.predict(pair.consumer, changed, program)
    assert torch.equal(first, second) and torch.isfinite(first).all()
    assert execution_settings(pair.consumer) == (1, 0.1)


def test_padded_targets_do_not_enter_cvae_posterior():
    pair = build_manipulation_pair(configuration())
    b = batch()
    program = pair.adapter.produce(pair.producer, b)
    torch.manual_seed(19)
    first = pair.adapter.predict(pair.consumer, b, program)
    altered = b["actions"].clone()
    altered[~b["valid_mask"]] = 10000
    torch.manual_seed(19)
    second = pair.adapter.predict(pair.consumer, {**b, "actions": altered}, program)
    assert all(torch.equal(a, c) for a, c in zip(first, second))


def test_temporal_ensemble_aligns_current_endpoint_and_resets():
    one = np.repeat(np.array([1.0, 10.0, 100.0])[:, None], 7, axis=1)
    two = np.repeat(np.array([2.0, 20.0, 200.0])[:, None], 7, axis=1)
    three = np.repeat(np.array([3.0, 30.0, 300.0])[:, None], 7, axis=1)
    ensemble = TemporalEnsembler(3, 0.1)
    assert np.allclose(ensemble.push(one), 1.0)
    assert np.allclose(ensemble.push(two), (2 + np.exp(-0.1) * 10) / (1 + np.exp(-0.1)))
    assert np.allclose(
        ensemble.push(three),
        (3 + np.exp(-0.1) * 20 + np.exp(-0.2) * 100) / (1 + np.exp(-0.1) + np.exp(-0.2)),
    )
    assert np.allclose(TemporalEnsembler(3, 0.1).push(two), 2.0)
    with pytest.raises(ValueError):
        execution_settings(object(), 5, 0.1)


def test_compact_cvae_supports_exact_higher_order_updates():
    pair = build_manipulation_pair(configuration())
    b = batch()
    b.pop("oracle_factors")
    fit = TensorRecords(b, ("f0", "f1"), ("a", "b"), "train_fit")
    query = TensorRecords(b, ("q0", "q1"), ("a", "b"), "train_outer_query")
    loss, _ = meta_objective(
        pair.producer,
        pair.consumer_factory,
        pair.adapter,
        fit,
        query,
        TrainConfig(updates=1, batch_size=2, checkpoints=(1,), query_batch_size=2),
        seeds=[1, 2],
    )
    gradients = torch.autograd.grad(loss, tuple(pair.producer.parameters()))
    assert all(torch.isfinite(g).all() for g in gradients)
    assert sum(g.abs().sum() for g in gradients) > 0
