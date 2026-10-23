"""Runnable recoding, paired learner conditions and frozen factor analysis."""

import json

import numpy as np
import pytest
import torch

from language_regularisation.analysis.interventions import WholeProgramRecoder, remove_code
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash
from language_regularisation.experiments.interventions import (
    FrozenRecodedProducer,
    collect_catalogue,
    run_acquisition_interventions,
)
from language_regularisation.training.core import SymbolicAdapter, TensorRecords, TrainConfig


class Producer(torch.nn.Module):
    channel = "discrete"

    def forward(self, x, y):
        ids = torch.cat((x[:, 0, :1] % 3, y[:, 0, :1] % 3), 1)
        return Program(
            torch.nn.functional.one_hot(ids, 3).float(), torch.ones_like(ids, dtype=torch.bool)
        )


class Consumer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(6, 4)

    def forward(self, x, program):
        return self.head(program.values.flatten(1))[:, None]


def records(partition="train_fit", novel=False):
    x = torch.tensor([[[0]], [[1]], [[2]], [[0]]])
    y = torch.tensor([[[0]], [[1]], [[2]], [[1]]])
    if novel:
        y[-1] = 2
    return TensorRecords(
        {"support_x": x, "support_y": y, "query_x": x[:, 0], "query_y": y[:, 0]},
        tuple(f"{partition}-{i}" for i in range(4)),
        ("a", "b", "c", "d"),
        partition,
    )


def test_no_goal_removes_length_and_whole_recode_preserves_variable_channel():
    values = torch.nn.functional.one_hot(torch.tensor([[1, 2, 0], [2, 1, 2], [2, 2, 0]]), 3).float()
    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    p = Program(values, mask)
    removed = remove_code(p)
    assert removed.mask.all() and removed.ids.eq(0).all()
    recoder = WholeProgramRecoder(p, 4)
    q = recoder(p)
    assert torch.equal(q.mask, p.mask) and q.values.shape == p.values.shape
    assert len({tuple(r[m].tolist()) for r, m in zip(q.ids, q.mask)}) == 3
    with pytest.raises(ValueError, match="catalogue"):
        recoder(
            Program(
                torch.nn.functional.one_hot(torch.zeros(1, 3, dtype=torch.long), 3).float(),
                mask[:1],
            )
        )


def test_intervention_conditions_keep_capacity_and_unknown_policy_is_explicit():
    source = Producer()
    adapter = SymbolicAdapter(strict=False)
    catalogue = collect_catalogue(source, adapter, records())
    x, y = records().tensors["support_x"], records().tensors["support_y"]
    for kind in (
        "identity",
        "rename",
        "whole_program",
        "remove_slot",
        "swap_slots",
        "no_code",
        "random",
        "shuffle_codes",
    ):
        variant = FrozenRecodedProducer(
            source, catalogue, {"kind": kind, "seed": 3, "slot": 1, "slots": [0, 1]}
        )
        code = variant(x, y).validate()
        assert code.values.shape == (4, 2, 3) and not code.values.requires_grad
        torch.testing.assert_close(code.values, variant(x, y).values)
    # Recoding declaration is part of module_hash, even for a parameterless source.
    assert module_hash(
        FrozenRecodedProducer(source, catalogue, {"kind": "no_code"})
    ) != module_hash(FrozenRecodedProducer(source, catalogue, {"kind": "random"}))
    novel = records("val_id", novel=True).tensors
    with pytest.raises(ValueError, match="catalogue"):
        FrozenRecodedProducer(source, catalogue, {"kind": "whole_program"})(
            novel["support_x"], novel["support_y"]
        )
    # Novel-evidence shuffle uses a deterministic train-catalogue sample, no eval fit.
    FrozenRecodedProducer(source, catalogue, {"kind": "shuffle_codes"})(
        novel["support_x"], novel["support_y"]
    ).validate()


def test_runner_pairs_seeds_and_retains_catalogue_failures(tmp_path):
    source = Producer()
    before = module_hash(source)
    settings = TrainConfig(updates=1, batch_size=2, checkpoints=(0, 1))
    result = run_acquisition_interventions(
        source,
        Consumer,
        SymbolicAdapter(strict=False),
        records(),
        records("val_id", novel=True),
        settings,
        tmp_path / "run",
        conditions=[
            {"name": "base", "kind": "identity"},
            {"name": "bijective", "kind": "whole_program"},
            {"name": "none", "kind": "no_code"},
        ],
        learner_seeds=[7, 11],
    )
    assert module_hash(source) == before
    assert result["conditions"]["bijective"]["status"] == "uncovered_query_codes"
    assert result["conditions"]["bijective"]["coverage"]["query"]["covered"] == 3
    assert [t["learner_seed"] for t in result["conditions"]["base"]["trials"]] == [7, 11]
    assert [t["learner_seed"] for t in result["conditions"]["none"]["trials"]] == [7, 11]
    assert (tmp_path / "run" / "complete.json").exists()
    stored = json.loads((tmp_path / "run" / "interventions.json").read_text())
    assert stored["catalogue"]["partition"] == "train_fit"
    assert stored["catalogue"]["query_targets_used"] == 0


def test_augmented_factor_collection_freezes_fit_before_ood(tmp_path):
    from language_regularisation.data.manipulation.manifests import SPLITS, prepare_manifest
    from language_regularisation.experiments.interventions import collect_factor_probes

    class PixelProducer(torch.nn.Module):
        def forward(self, image):
            ids = (image[:, :, 0, 0] * 255).round().long() % 4
            return Program(F.one_hot(ids, 4).float(), torch.ones_like(ids, dtype=torch.bool))

    from torch.nn import functional as F

    def render(category, seed, diameters):
        image = np.empty((128, 128, 3), np.uint8)
        image[:] = category.tuple
        image[1, 1] = seed % 255
        return image

    manifest = tmp_path / "manifest.json"
    prepare_manifest(manifest, {split: 2 for split in SPLITS}, paired_fraction=0)
    source = PixelProducer()
    before = module_hash(source)
    fitted = collect_factor_probes(
        source, manifest, tmp_path / "fit", renderings=2, renderer=render
    )
    assert len(fitted["records"]) == 4 and fitted["source_hash"] == before
    assert all(
        value == 1 for value in fitted["code_diagnostics"]["augmentation_pair_agreement"].values()
    )
    final = collect_factor_probes(
        source,
        manifest,
        tmp_path / "final",
        partition="test_ood",
        renderings=2,
        probe_path=tmp_path / "fit/probe.json",
        renderer=render,
    )
    assert final["probe_file_sha256"] and final["probe"]["probe"]["training_partition"] == "val_id"
    with pytest.raises(ValueError, match="before final"):
        collect_factor_probes(
            source, manifest, tmp_path / "leak", partition="test_ood", renderer=render
        )
    assert module_hash(source) == before


def test_holistic_one_slot_factor_probe_is_supported():
    from language_regularisation.analysis.structure import fit_factor_probe

    fitted = fit_factor_probe(
        [[0], [1], [2]], [[0, 1, 2], [1, 2, 0], [2, 0, 1]], alphabet=3, partition="val_id"
    )
    assert fitted.slots == (0, 0, 0)
    assert fitted.predict([[1]]).tolist() == [[1, 2, 0]]


def test_physical_frozen_pair_runner_reports_closed_loop_and_coverage(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from torch.nn import functional as F

    from language_regularisation.data.manipulation.episodes import Normalisation
    from language_regularisation.data.manipulation.manifests import SPLITS, prepare_manifest
    from language_regularisation.experiments import interventions, manipulation
    from language_regularisation.training.core import ManipulationAdapter

    class ImageProducer(torch.nn.Module):
        def forward(self, image):
            ids = torch.zeros(len(image), 3, dtype=torch.long)
            return Program(F.one_hot(ids, 4).float(), torch.ones_like(ids, dtype=torch.bool))

    source = ImageProducer()
    consumer = torch.nn.Linear(1, 1)
    norm = Normalisation(np.zeros(7), np.ones(7), np.zeros(7), np.ones(7), ())
    manifest = tmp_path / "manifest.json"
    decl = prepare_manifest(manifest, {split: 1 for split in SPLITS}, paired_fraction=0)
    fit = TensorRecords(
        {"exemplar": torch.rand(2, 3, 128, 128)}, ("fit0", "fit1"), ("a", "b"), "train_fit"
    )
    pair = SimpleNamespace(producer=source, consumer=consumer, adapter=ManipulationAdapter())
    saved = {
        "kind": "manipulation",
        "config": {"training": {}},
        "producer": source.state_dict(),
        "producer_hash": module_hash(source),
        "consumer": consumer.state_dict(),
        "normalisation": norm.to_dict(),
        "scene_manifest_sha256": decl["sha256"],
    }
    torch.save(saved, tmp_path / "checkpoint.pt")
    monkeypatch.setattr(
        manipulation,
        "_corpora",
        lambda *args, **kw: (
            TrainConfig(),
            pair,
            fit,
            None,
            None,
            norm,
            {"scene_manifest_sha256": decl["sha256"]},
        ),
    )
    monkeypatch.setattr(
        interventions,
        "physical_catalogue_coverage",
        lambda *args, **kw: {"covered": 1, "total": 1, "fraction": 1.0, "unknown_record_ids": []},
    )
    before = module_hash(consumer)

    def rows(producer, model, normalisation, declaration, split, **kwargs):
        code = producer(torch.zeros(1, 3, 128, 128)).validate()
        assert code.values.shape == (1, 3, 4)
        return [{"success": False, "record_id": "declared"}]

    monkeypatch.setattr(interventions, "_physical_rows", rows)
    result = interventions.physical(
        tmp_path / "checkpoint.pt",
        manifest,
        "train",
        "val",
        tmp_path / "out",
        {"conditions": [{"kind": "identity"}, {"kind": "no_code"}]},
    )
    assert result["conditions"]["no_code"]["status"] == "complete"
    assert result["conditions"]["identity"]["success_rate"] == 0
    assert module_hash(consumer) == before
