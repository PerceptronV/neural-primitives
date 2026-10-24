"""An optimiser/sampler continuation must match uninterrupted constant-rate training."""

import copy

import pytest
import torch

from experiments.object_selection.continue_training import train_more
from experiments.object_selection.data import SelectionRecords, declare
from experiments.object_selection.model import SelectionConsumer, SelectionProducer
from language_regularisation.common.provenance import module_hash


def test_recovery_matches_uninterrupted_updates_and_rejects_mismatch(tmp_path):
    m = declare(22, (1,) * 5, (4,) * 5)
    bank = torch.randint(0, 256, (len(m["images"]), 3, 32, 32), dtype=torch.uint8)
    pool = SelectionRecords(bank, m["splits"]["train_fit"][:9], "train_fit")
    p, c = SelectionProducer(score_normalisation="slot_layernorm"), SelectionConsumer()
    reference_p, reference_c = copy.deepcopy(p), copy.deepcopy(c)
    cfg = {"batch_size": 4, "learning_rate": 1e-4}
    settings = {
        "additional_updates": 4,
        "seed": 0,
        "save_interval": 1,
        "diagnostic_interval": 1,
        "optimiser_initialisation": "fresh Adam",
    }
    for name in ("whole", "prefix", "suffix", "bad"):
        (tmp_path / name).mkdir()
    train_more(
        reference_p, reference_c, pool, cfg, settings, "cpu", tmp_path / "whole", {}, {"updates": 0}
    )
    settings["additional_updates"] = 2
    train_more(p, c, pool, cfg, settings, "cpu", tmp_path / "prefix", {}, {"updates": 0})
    recovery = torch.load(tmp_path / "prefix/recovery.pt", weights_only=False)
    with pytest.raises(ValueError, match="inherited update"):
        train_more(
            p,
            c,
            pool,
            cfg,
            settings,
            "cpu",
            tmp_path / "bad",
            {},
            {"updates": 3},
            recovery=recovery,
        )
    with pytest.raises(ValueError, match="sampler dimensions"):
        train_more(
            p,
            c,
            pool,
            {**cfg, "batch_size": 3},
            settings,
            "cpu",
            tmp_path / "bad",
            {},
            {"updates": 2},
            recovery=recovery,
        )
    bad_p = copy.deepcopy(p)
    with torch.no_grad():
        bad_p.head.bias.add_(1)
    with pytest.raises(ValueError, match="recovery parameters"):
        train_more(
            bad_p,
            c,
            pool,
            cfg,
            settings,
            "cpu",
            tmp_path / "bad",
            {},
            {"updates": 2},
            recovery=recovery,
        )
    settings["optimiser_initialisation"] = "restored Adam"
    train_more(
        p, c, pool, cfg, settings, "cpu", tmp_path / "suffix", {}, {"updates": 2}, recovery=recovery
    )
    assert module_hash(p) == module_hash(reference_p)
    assert module_hash(c) == module_hash(reference_c)
    full = torch.load(tmp_path / "whole/recovery.pt", weights_only=False)
    resumed = torch.load(tmp_path / "suffix/recovery.pt", weights_only=False)
    assert resumed["total_update"] == 4
    assert full["seen_examples"] == resumed["seen_examples"]
    for key in ("order", "rng"):
        assert torch.equal(full["schedule"][key], resumed["schedule"][key])
    assert full["schedule"]["offset"] == resumed["schedule"]["offset"]
    for key, state in full["optimiser"]["state"].items():
        for field, value in state.items():
            assert torch.equal(value, resumed["optimiser"]["state"][key][field])
