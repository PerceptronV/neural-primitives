import copy

import numpy as np
import pytest
import torch

from language_regularisation.common.provenance import module_hash
from language_regularisation.data.manipulation.episodes import Normalisation
from language_regularisation.data.manipulation.manifests import SPLITS, prepare_manifest
from language_regularisation.evaluation.manipulation.checkpoints import evaluate_checkpoint
from language_regularisation.models.manipulation import ACTConsumer, ExemplarProducer


def test_checkpoint_requires_bound_scene_producer_and_consumer(tmp_path, monkeypatch):
    declaration = prepare_manifest(tmp_path / "scenes.json", {s: 1 for s in SPLITS})
    model = {"layers": 1, "horizon": 2}
    producer, consumer = ExemplarProducer(), ACTConsumer(**model)
    norm = Normalisation(np.zeros(7), np.ones(7), np.zeros(7), np.ones(7), ()).to_dict()
    valid = {
        "kind": "manipulation",
        "config": {"model": model},
        "producer": producer.state_dict(),
        "consumer": consumer.state_dict(),
        "producer_hash": module_hash(producer),
        "normalisation": norm,
        "scene_manifest_sha256": declaration["sha256"],
        "training_collection_sha256": "training-bundle",
        "validation_collection_sha256": "validation-bundle",
    }
    replacement = {
        "kind": "manipulation_consumer",
        "consumer": consumer.state_dict(),
        "producer_hash": valid["producer_hash"],
        "normalisation": norm,
        "scene_manifest_sha256": declaration["sha256"],
        "training_collection_sha256": "training-bundle",
        "validation_collection_sha256": "validation-bundle",
    }

    def forbidden_render(*args, **kwargs):
        raise AssertionError("Unverified checkpoint reached physical evaluation")

    monkeypatch.setattr(
        "language_regularisation.evaluation.manipulation.checkpoints.render_exemplar",
        forbidden_render,
    )
    for key in ("producer_hash", "scene_manifest_sha256"):
        bad = dict(valid)
        bad[key] = "tampered"
        torch.save(bad, tmp_path / "policy.pt")
        with pytest.raises(ValueError, match="hash|manifest"):
            evaluate_checkpoint(
                tmp_path / "policy.pt", tmp_path / "scenes.json", "test_id", tmp_path / "output"
            )
        assert not (tmp_path / "output").exists()
    torch.save(valid, tmp_path / "policy.pt")
    bad_replacements = [consumer.state_dict()]
    for key in (
        "producer_hash",
        "scene_manifest_sha256",
        "training_collection_sha256",
        "validation_collection_sha256",
    ):
        bad = dict(replacement)
        bad[key] = "tampered"
        bad_replacements.append(bad)
    bad = copy.deepcopy(replacement)
    bad["normalisation"]["action_mean"][0] = 100
    bad_replacements.append(bad)
    for bad in bad_replacements:
        torch.save(bad, tmp_path / "consumer.pt")
        with pytest.raises(ValueError):
            evaluate_checkpoint(
                tmp_path / "policy.pt",
                tmp_path / "scenes.json",
                "test_id",
                tmp_path / "output",
                consumer_checkpoint=tmp_path / "consumer.pt",
            )
        assert not (tmp_path / "output").exists()
