import json
from pathlib import Path

import pytest
import torch

from experiments.object_selection.cycle_experiment import fresh_models
from language_regularisation.common.provenance import module_hash


def config():
    return json.loads(Path("configs/object_selection/fresh_gradual_cycle16x8.json").read_text())


def test_fresh_models_are_repeatable_without_any_checkpoint_loading(monkeypatch):
    def reject_loading(*args, **kwargs):
        raise AssertionError("Fresh initialisation must not load a checkpoint")

    monkeypatch.setattr(torch, "load", reject_loading)
    cfg = config()
    p, c = fresh_models(cfg, "cpu")
    other_p, other_c = fresh_models(cfg, "cpu")
    assert (module_hash(p), module_hash(c)) == (module_hash(other_p), module_hash(other_c))
    assert p is not other_p and c is not other_c
    assert cfg["joint_updates"] == cfg["cycle_ramp_updates"] == 24000
    assert cfg["inherited_updates"] == 0


def test_fresh_run_rejects_any_inheritance_configuration():
    cfg = config()
    for key in ["predecessor_checkpoint", "predecessor_recovery", "resume_from", "checkpoint"]:
        with pytest.raises(ValueError, match="cannot inherit"):
            fresh_models({**cfg, key: "old-checkpoint.pt"}, "cpu")
    with pytest.raises(ValueError, match="cannot inherit"):
        fresh_models({**cfg, "inherited_updates": 24000}, "cpu")
