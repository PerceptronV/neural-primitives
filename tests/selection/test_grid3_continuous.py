"""The grid3 continuous control preserves 128 real values and rejects auxiliaries."""

import json
from pathlib import Path

import pytest
import torch

from experiments.object_selection.run import producer
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash
from scripts.run_selection_grid3_continuous import validate_recipe


def recipe():
    return json.loads(Path("configs/object_selection/grid3_continuous128_v1.json").read_text())


def test_continuous128_keeps_matching_weights_and_unquantised_values(monkeypatch):
    cfg = recipe()
    validate_recipe(cfg)
    p = producer("continuous", cfg, 0, "cpu")
    discrete = producer("learned", {**cfg, "score_normalisation": "slot_layernorm"}, 0, "cpu")
    assert module_hash(p) == module_hash(discrete)

    def no_ids(self):
        raise AssertionError("Continuous values must never become symbol IDs")

    monkeypatch.setattr(Program, "ids", property(no_ids))
    evidence = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
    z = p(evidence).validate()
    assert z.channel == "continuous" and z.values.shape == (2, 16, 8)
    assert torch.equal(z.values.flatten(1), p.head(p.vision(evidence)))
    assert torch.any((z.values != 0) & (z.values != 1))


@pytest.mark.parametrize(
    "change",
    [
        {"cycle_weight": 0.1},
        {"resume_from": "old.pt"},
        {"score_normalisation": "slot_layernorm"},
    ],
)
def test_continuous_control_rejects_discrete_auxiliaries_and_inheritance(change):
    with pytest.raises(ValueError):
        validate_recipe({**recipe(), **change})
