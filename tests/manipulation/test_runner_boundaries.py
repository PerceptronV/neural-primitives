"""Checkpoint provenance remains valid when a physical policy is continued."""

import json
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from language_regularisation.common.provenance import module_hash
from language_regularisation.experiments import manipulation
from language_regularisation.training.core import TrainConfig


class StubRecords:
    metadata: ClassVar[list[dict[str, str]]] = [{"family_id": "train"}]
    task_ids = ("goal",)

    def __len__(self):
        return 1

    def batch(self, *_args):
        return {"state": torch.zeros(1, 7)}


def case(tmp_path, monkeypatch, *, representation=False, missing_consumer=False):
    producer, consumer = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    representation_payload = {"producer_hash": module_hash(producer), "costs": {"flops": 50}}
    pair = SimpleNamespace(
        producer=producer,
        consumer=consumer,
        consumer_factory=lambda: torch.nn.Linear(1, 1),
        adapter=SimpleNamespace(privileged_oracle=False),
        condition="frozen_vq" if representation else "learned_exemplar",
        model_config={},
        representation=representation_payload if representation else None,
    )
    norm = SimpleNamespace(to_dict=lambda: {"training_families": ["train"]})
    bindings = {
        "scene_manifest_sha256": "scene",
        "training_collection_sha256": "train",
        "validation_collection_sha256": "val",
    }
    saved = {
        "kind": "manipulation",
        "producer": producer.state_dict(),
        "consumer": None if missing_consumer else consumer.state_dict(),
        "producer_hash": module_hash(producer),
        "consumer_hash": module_hash(consumer),
        "condition": pair.condition,
        "effective_model": {},
        "normalisation": norm.to_dict(),
        "representation": (
            {**representation_payload, "producer_hash": "other-pretraining"}
            if representation
            else None
        ),
        **bindings,
    }
    path = tmp_path / "checkpoint.pt"
    torch.save(saved, path)
    (tmp_path / "training.json").write_text(json.dumps({"costs": {"flops": 100}}))
    records = StubRecords()
    monkeypatch.setattr(
        manipulation,
        "_corpora",
        lambda *_args, **_kwargs: (
            TrainConfig(updates=1, checkpoints=(1,)),
            pair,
            records,
            records,
            records,
            norm,
            bindings,
        ),
    )
    monkeypatch.setattr(
        manipulation,
        "ordinary_training",
        lambda *_args, **_kwargs: (consumer, {"costs": {"flops": 3}}),
    )
    return {
        "initial_checkpoint": str(path),
        "regime": "joint",
        "training": {"updates": 1, "checkpoints": [1]},
    }


def test_frozen_vq_warm_start_cannot_claim_a_different_pretraining_checkpoint(
    tmp_path, monkeypatch
):
    config = case(tmp_path, monkeypatch, representation=True)
    with pytest.raises(ValueError, match="representation"):
        manipulation.train_manipulation(config, "train", "val", tmp_path / "out")


def test_persistent_continuation_requires_the_source_resident(tmp_path, monkeypatch):
    config = case(tmp_path, monkeypatch, missing_consumer=True)
    with pytest.raises(ValueError, match="resident"):
        manipulation.train_manipulation(config, "train", "val", tmp_path / "out")
