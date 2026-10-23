"""Adversarial completion-review regressions, written before their fixes."""

import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from language_regularisation.common.provenance import module_hash
from language_regularisation.data.base import Episode, Pair
from language_regularisation.data.manifests import _provenance
from language_regularisation.experiments import io, symbolic
from language_regularisation.models.symbolic import SymbolicConfig, make_producer
from language_regularisation.training import sample_efficiency
from language_regularisation.training.core import TensorRecords, TrainConfig


def _records():
    return TensorRecords(
        {"value": torch.arange(4)[:, None]},
        ("row0", "row1", "row2", "row3"),
        ("a", "b", "a", "b"),
        "train_fit",
        example_ids=("a:x", "b:x", "a:x", "b:x"),
    )


def test_nested_budgets_count_unique_source_input_labels(monkeypatch):
    captured = []

    def capture(_producer, _factory, _adapter, fit, _query, _config, **_kwargs):
        captured.append(fit)
        return SimpleNamespace(curve=[], costs={})

    monkeypatch.setattr(sample_efficiency, "acquire", capture)
    for seed in range(12):
        sample_efficiency.nested_acquisition(
            None,
            None,
            None,
            _records(),
            None,
            TrainConfig(updates=1, batch_size=2, checkpoints=(1,)),
            seed=seed,
            budgets=(2,),
            passes=1,
        )
    assert all(len(set(record.example_ids)) == 2 for record in captured)
    with pytest.raises(ValueError, match="distinct"):
        sample_efficiency.nested_acquisition(
            None,
            None,
            None,
            _records(),
            None,
            TrainConfig(updates=1, batch_size=2, checkpoints=(1,)),
            seed=0,
            budgets=(4,),
            passes=1,
        )


def _write_loader_case(root, *, actual_partition="train_fit", duplicate_metadata=False):
    root.mkdir(parents=True, exist_ok=True)
    episode = Episode("example", actual_partition, (Pair((1,), 2),), (Pair((2,), 3),))
    learner = root / "train_fit.jsonl"
    learner.write_text(json.dumps(episode.to_dict()) + "\n")
    metadata = {"id": "example", "canonical_source": "f", "attributes": {}}
    sidecar = root / "train_fit.metadata.jsonl"
    sidecar.write_text((json.dumps(metadata) + "\n") * (2 if duplicate_metadata else 1))
    manifest = {
        "status": "complete",
        "diagnostic": True,
        "checksums": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (learner, sidecar)
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest))


def test_loader_rejects_relabelled_held_out_episode(tmp_path):
    _write_loader_case(tmp_path, actual_partition="test_ood")
    with pytest.raises(ValueError, match="partition"):
        io.load_records(tmp_path, "train_fit")


def test_loader_rejects_duplicate_evaluator_identity(tmp_path):
    _write_loader_case(tmp_path, duplicate_metadata=True)
    with pytest.raises(ValueError, match="Duplicate"):
        io.load_records(tmp_path, "train_fit")


def _warm_start_case(tmp_path, *, different_manifest=False, source_diagnostic=False):
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"status": "complete", "diagnostic": False}))
    cfg = SymbolicConfig(
        observation_vocab=156,
        width=8,
        heads=2,
        feedforward=16,
        encoder_layers=1,
        executor_layers=1,
        program_length=1,
    )
    producer = make_producer("neo", cfg)
    digest = hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
    checkpoint = {
        "architecture": "neo",
        "model_config": asdict(cfg),
        "producer": producer.state_dict(),
        "consumer": producer.reference.state_dict(),
        "producer_hash": module_hash(producer),
        "reference_resident": True,
        "data_manifest_sha256": "other-split" if different_manifest else digest,
        "diagnostic": source_diagnostic,
        "regime": "joint",
        "config": {"support_count": 1},
    }
    path = tmp_path / "warm.pt"
    torch.save(checkpoint, path)
    (tmp_path / "training.json").write_text(json.dumps({"costs": {"flops": 123}}))
    config = {
        "architecture": "neo",
        "regime": "joint",
        "model": asdict(cfg),
        "training": {"updates": 1, "checkpoints": [1]},
        "warm_start": str(path),
    }
    return config, data


@pytest.mark.parametrize("case", ["manifest", "diagnostic"])
def test_warm_start_rejects_cross_split_or_diagnostic_inheritance(tmp_path, case):
    config, data = _warm_start_case(
        tmp_path, different_manifest=case == "manifest", source_diagnostic=case == "diagnostic"
    )
    with pytest.raises(ValueError, match=case):
        symbolic.train(config, data, tmp_path / "out")


def test_neo_persistent_continuation_separates_reference_like_reset(tmp_path, monkeypatch):
    config, data = _warm_start_case(tmp_path)
    record = _records()
    monkeypatch.setattr(symbolic, "load_records", lambda *args, **kwargs: record)
    observed = []

    def capture(producer, consumer, *_args, **_kwargs):
        observed.append((producer, consumer))
        return consumer, {"costs": {"flops": 456}}

    monkeypatch.setattr(symbolic, "ordinary_training", capture)
    symbolic.train(config, data, tmp_path / "out")
    producer, consumer = observed[0]
    assert producer.reference is not consumer
    assert not ({id(p) for p in producer.parameters()} & {id(p) for p in consumer.parameters()})
    assert module_hash(producer.reference) == module_hash(consumer)
    saved = json.loads((tmp_path / "out" / "training.json").read_text())
    assert saved["costs"]["flops_including_warm_start"] == 579


def test_generator_provenance_does_not_follow_callers_working_directory(tmp_path, monkeypatch):
    from language_regularisation.data import manifests

    root = Path(manifests.__file__).resolve().parents[3]
    expected = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    monkeypatch.chdir(tmp_path)
    record = _provenance()
    assert record["git_sha"] == expected
    assert (
        record["dependency_lock_sha256"]
        == hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest()
    )
