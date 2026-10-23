"""Unsupervised VQ, hard export, fit-only data and permanent-freeze guards."""

import json

import numpy as np
import pytest
import torch

from language_regularisation.common.provenance import module_hash
from language_regularisation.data.manipulation.episodes import DemonstrationEpisode, Normalisation
from language_regularisation.experiments.manipulation_data import DemonstrationRecords
from language_regularisation.experiments.representation import (
    ExemplarRecords,
    RepresentationTraining,
    load_frozen,
    pretrain_records,
)
from language_regularisation.models.manipulation.vq import (
    FrozenProducer,
    VQConfig,
    VQExemplarProducer,
)


def fit_records(tmp_path):
    paths = []
    for i, family in enumerate(("one", "one", "two", "three")):
        path = tmp_path / f"episode-{i}.npz"
        # Repeated family plus duplicate pixels in two different families.
        pixel = 60 if family in {"one", "two"} else 200
        DemonstrationEpisode(
            np.full((128, 128, 3), pixel, dtype=np.uint8),
            np.zeros((2, 128, 128, 3), dtype=np.uint8),
            np.zeros((2, 7), np.float32),
            np.zeros((2, 7), np.float32),
            {"family_id": family, "split": "train", "success": True, "category": i},
        ).save(path)
        paths.append(path)
    norm = Normalisation(np.zeros(7), np.ones(7), np.zeros(7), np.ones(7), ("one", "two", "three"))
    return DemonstrationRecords(paths, norm, "train_fit", horizon=1)


def test_reconstruction_vq_has_finite_encoder_decoder_codebook_gradients():
    torch.manual_seed(2)
    model = VQExemplarProducer(VQConfig(latent_dim=8))
    images = torch.rand(2, 3, 128, 128)
    before = module_hash(model)
    loss, terms = model.pretraining_loss(images)
    assert {"reconstruction", "commitment", "codebook"} <= terms.keys()
    assert terms["commitment"] > 0 and terms["codebook"] > 0
    loss.backward()
    for p in (model.encoder[0].weight, model.codebook, model.decoder[-2].weight):
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
    assert module_hash(model) == before, "Forward/backward must not mutate EMA buffers"
    program = model(images).validate()
    assert program.values.shape == (2, 3, 4) and program.mask.all()
    assert set(program.values.unique().tolist()) <= {0.0, 1.0}
    with pytest.raises(ValueError):
        model(torch.ones_like(images) * 255)


def test_frozen_wrapper_survives_training_and_carries_only_discrete_symbols():
    producer = FrozenProducer(VQExemplarProducer(VQConfig(latent_dim=8)))
    before = module_hash(producer)
    producer.train()
    assert not any(m.training for m in producer.modules())
    assert not any(p.requires_grad for p in producer.parameters())
    program = producer(torch.rand(2, 3, 128, 128)).validate()
    assert not program.values.requires_grad and not program.diagnostics
    consumer = torch.nn.Linear(12, 7)
    optimizer = torch.optim.Adam(list(producer.parameters()) + list(consumer.parameters()), lr=0.01)
    consumer(program.values.flatten(1)).square().mean().backward()
    optimizer.step()
    assert module_hash(producer) == before
    assert all(p.grad is None for p in producer.parameters())
    with pytest.raises(ValueError):
        producer.requires_grad_(True)


def test_exemplar_allocation_ignores_actions_and_labels_and_rejects_wrong_partition(tmp_path):
    records = fit_records(tmp_path)
    # Any accidental normal BC batching should fail: only exemplar archive keys may be read.
    records.batch = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("BC data read"))
    examples = ExemplarRecords(records)
    assert len(examples) == 2
    assert len(examples.provenance["candidate_families"]) == 3
    assert (
        examples.provenance["deduplication"] == "first episode per family, then exact RGB SHA-256"
    )
    assert examples.batch([0]).shape == (1, 3, 128, 128)
    assert "category" not in json.dumps(examples.provenance)
    records.partition = "train_outer_query"
    with pytest.raises(ValueError, match="train_fit"):
        ExemplarRecords(records)


def test_checkpoint_workflow_detects_tampering_and_wrong_manifest(tmp_path):
    records = fit_records(tmp_path)
    result = pretrain_records(
        records,
        tmp_path / "run",
        VQConfig(latent_dim=8),
        RepresentationTraining(updates=2, batch_size=2, seed=7),
        provenance={"scene_manifest_sha256": "declared-scenes"},
    )
    assert result["status"] == "complete"
    checkpoint = tmp_path / "run" / "checkpoint.pt"
    frozen = load_frozen(checkpoint, expected_scene_manifest_sha256="declared-scenes")
    loaded = torch.load(checkpoint, weights_only=True)
    assert loaded["pretraining_partition"] == "train_fit"
    assert (
        loaded["objective"]
        == "RGB reconstruction + codebook MSE + commitment_weight * commitment MSE"
    )
    assert loaded["data"]["distinct_exemplars"] == 2
    assert loaded["normalisation"]["rgb"] == "uint8 / 255; no fitted image statistics"
    assert loaded["data"]["labels_used"] is False
    assert loaded["producer_hash"] == module_hash(frozen.base)
    torch.testing.assert_close(frozen(torch.rand(1, 3, 128, 128)).values.sum(-1), torch.ones(1, 3))
    with pytest.raises(ValueError, match="scene declaration"):
        load_frozen(checkpoint, expected_scene_manifest_sha256="different")
    loaded["producer"]["codebook"][0, 0] += 1
    torch.save(loaded, tmp_path / "tampered.pt")
    with pytest.raises(ValueError, match="hash"):
        load_frozen(tmp_path / "tampered.pt")


def test_condition_factory_direct_oracle_and_embedded_vq(tmp_path):
    from language_regularisation.models.manipulation.factory import build_manipulation_pair
    from language_regularisation.training.core import ManipulationAdapter

    settings = {"model": {"layers": 1, "horizon": 1, "dropout": 0.0}}
    image = torch.rand(1, 3, 128, 128)
    direct = build_manipulation_pair(settings | {"condition": "direct"})
    assert direct.condition == "direct_exemplar"
    code = direct.adapter.produce(direct.producer, {"exemplar": image})
    assert code.channel == "continuous" and code.values.shape == (1, 64, 256)
    assert direct.consumer(image, torch.zeros(1, 7), code).shape == (1, 1, 7)
    oracle = build_manipulation_pair(settings | {"condition": "oracle"})
    evidence = {"oracle_factors": torch.tensor([[0, 2, 3]])}
    assert oracle.adapter.produce(oracle.producer, evidence).ids.tolist() == [[0, 2, 3]]
    with pytest.raises(ValueError, match="oracle_factors"):
        oracle.adapter.produce(oracle.producer, {"exemplar": image})
    with pytest.raises(ValueError, match="exemplar"):
        ManipulationAdapter().produce(oracle.producer, evidence)
    with pytest.raises(ValueError, match="learnable"):
        build_manipulation_pair(settings | {"condition": "oracle", "regime": "acquisition"})
    pretrain_records(
        fit_records(tmp_path),
        tmp_path / "representation",
        VQConfig(latent_dim=4),
        RepresentationTraining(updates=1, batch_size=1),
    )
    payload = torch.load(tmp_path / "representation/checkpoint.pt", weights_only=True)
    pair = build_manipulation_pair(
        settings | {"condition": "vq"}, representation_checkpoint=payload
    )
    assert pair.representation is payload
    assert not any(p.requires_grad for p in pair.producer.parameters())
    assert pair.adapter.produce(pair.producer, {"exemplar": image}).values.shape == (1, 3, 4)
    assert not set(map(id, pair.producer.parameters())) & set(map(id, pair.consumer.parameters()))
    with pytest.raises(ValueError, match="dimensions"):
        build_manipulation_pair(
            {"condition": "vq", "model": {"alphabet": 8}}, representation_checkpoint=payload
        )
    with pytest.raises(ValueError, match="families"):
        build_manipulation_pair(
            settings | {"condition": "vq"},
            representation_checkpoint=payload,
            expected_training_families={"other"},
        )
