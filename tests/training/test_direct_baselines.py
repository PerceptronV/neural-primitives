"""Executable baseline contracts, including fold-local adaptation and leakage guards."""

import inspect
from dataclasses import asdict

import pytest
import torch

from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash
from language_regularisation.data.manifests import generate_manifest
from language_regularisation.data.sequence import SequenceSource
from language_regularisation.evaluation.test_time_training import (
    AdaptationConfig,
    adapt_consumer,
    adapt_direct,
)
from language_regularisation.experiments import direct, original_controls
from language_regularisation.models.symbolic import (
    SymbolicConfig,
    make_consumer,
    make_direct_predictor,
)


def config():
    return SymbolicConfig(
        observation_vocab=156,
        max_observation_length=64,
        width=8,
        heads=2,
        feedforward=16,
        encoder_layers=1,
        executor_layers=1,
        alphabet_size=4,
        program_length=2,
    )


def observations():
    from language_regularisation.data.serialization import TypedSerializer

    codec = TypedSerializer()
    x = torch.tensor([[codec.encode_inputs(((1, 2),)), codec.encode_inputs(((3, 4),))]])
    y = torch.tensor([[codec.encode_output((2, 1)), codec.encode_output((4, 3))]])
    query = torch.tensor([codec.encode_inputs(((5, 6),))])
    return x, y, query


def test_test_time_training_uses_support_only_and_resets_each_task():
    model = make_direct_predictor(config())
    before = module_hash(model)
    x, y, query = observations()
    settings = AdaptationConfig(updates=2, learning_rate=0.01, max_executor_example_calls=10)
    result = adapt_direct(
        model,
        x.expand(2, -1, -1),
        y.expand(2, -1, -1),
        query.expand(2, -1),
        settings,
        task_seeds=(7, 7),
    )
    assert result.predictions.shape == (2, 64, 156)
    torch.testing.assert_close(result.predictions[0], result.predictions[1])
    assert module_hash(model) == before
    assert all(row["initial_model_hash"] == before for row in result.task_records)
    assert result.costs["executor_example_calls"] == 10
    assert result.costs["query_targets_used"] == 0
    assert "query_y" not in inspect.signature(adapt_direct).parameters
    assert "query_y" not in inspect.signature(adapt_consumer).parameters
    with pytest.raises(ValueError, match="exceeds"):
        adapt_direct(model, x, y, query, AdaptationConfig(updates=2, max_executor_example_calls=4))


def test_consumer_adaptation_preserves_base_and_frozen_code():
    model = make_consumer(config())
    x, y, query = observations()
    code = Program(
        torch.nn.functional.one_hot(torch.tensor([[1, 2]]), 4).float(),
        torch.ones(1, 2, dtype=torch.bool),
    )
    before, original = module_hash(model), code.values.clone()
    result = adapt_consumer(model, code, x, y, query, AdaptationConfig(updates=1))
    assert result.predictions.shape == (1, 64, 156)
    assert module_hash(model) == before and torch.equal(original, code.values)


def test_direct_and_original_controls_are_runnable_on_verified_manifests(tmp_path):
    data = tmp_path / "data"
    generate_manifest(
        SequenceSource("SHIFT-L"),
        data,
        {"train_fit": 4, "train_outer_query": 2, "val_id": 2, "test_id": 2, "test_ood": 2},
        diagnostic=True,
    )
    settings = {
        "diagnostic": True,
        "seed": 9,
        "support_count": 1,
        "model": asdict(config()),
        "training": {"updates": 1, "batch_size": 2, "checkpoints": [1], "learning_rate": 0.001},
        "selection_interval": 1,
    }
    outcome = direct.train(settings, data, tmp_path / "direct")
    assert outcome["diagnostic"]
    direct.evaluate(tmp_path / "direct/checkpoint.pt", data, tmp_path / "eval", {"batch_size": 2})
    with pytest.raises(ValueError, match="Diagnostic"):
        direct.evaluate(tmp_path / "direct/checkpoint.pt", data, tmp_path / "final", {}, final=True)
    for architecture, quantizer in (
        ("nli", "categorical"),
        ("neo", "categorical"),
        ("neo", "normalized_vq"),
    ):
        name = f"{architecture}-{quantizer}"
        result = original_controls.train(
            settings
            | {
                "architecture": architecture,
                "model": settings["model"] | {"neo_quantizer": quantizer},
            },
            data,
            tmp_path / name,
        )
        assert result["diagnostic"]
        checkpoint = torch.load(tmp_path / name / "checkpoint.pt", weights_only=False)
        assert checkpoint["support_count"] == 1
        assert checkpoint["regime"] == "original-objective" and not checkpoint["paper_reproduction"]


def test_adaptation_enables_gradients_inside_outer_evaluation_context():
    model = make_direct_predictor(config())
    x, y, query = observations()
    with torch.no_grad():
        result = adapt_direct(model, x, y, query, AdaptationConfig(updates=1))
    assert (
        result.task_records[0]["adapted_model_hash"] != result.task_records[0]["initial_model_hash"]
    )


def test_direct_warm_start_binds_data_model_evidence_and_costs(tmp_path):
    import json

    data = tmp_path / "data"
    generate_manifest(
        SequenceSource("SHIFT-L"),
        data,
        {"train_fit": 4, "train_outer_query": 2, "val_id": 2, "test_id": 2, "test_ood": 2},
        diagnostic=True,
    )
    settings = {
        "diagnostic": True,
        "seed": 3,
        "support_count": 1,
        "model": asdict(config()),
        "training": {"updates": 1, "batch_size": 1, "checkpoints": [1]},
        "selection_interval": 1,
    }
    direct.train(settings, data, tmp_path / "base")
    path = tmp_path / "base/checkpoint.pt"
    original = torch.load(path, weights_only=False)
    for key, value, pattern in (
        ("data_manifest_sha256", "wrong", "manifest"),
        ("support_count", 2, "support count"),
        ("model_hash", "wrong", "model hash"),
    ):
        torch.save(original | {key: value}, path)
        with pytest.raises(ValueError, match=pattern):
            direct.train(settings | {"warm_start": str(path)}, data, tmp_path / key)
    torch.save(original, path)
    direct.train(settings | {"warm_start": str(path)}, data, tmp_path / "continuation")
    record = json.loads((tmp_path / "continuation/training.json").read_text())
    assert record["warm_start_provenance"]["source_training_record_sha256"]
    assert record["costs"]["flops_including_warm_start"] > record["costs"]["flops"]
