import copy
import json
from pathlib import Path

import pytest

from scripts.run_selection_cycle_grid import cell_config, validate_spec


def test_exact_grid_exclusion_and_reuse_guard():
    spec = json.loads(Path("configs/object_selection/cycle_ramp_grid.json").read_text())
    validate_spec(spec)
    bad = copy.deepcopy(spec)
    bad["cells"].append(copy.deepcopy(bad["cells"][0]))
    with pytest.raises(ValueError):
        validate_spec(bad)
    bad = copy.deepcopy(spec)
    bad["cells"][0].update(slots=4, alphabet=2, label="slots4_alphabet2")
    with pytest.raises(ValueError):
        validate_spec(bad)
    bad = copy.deepcopy(spec)
    bad["cells"][0]["reuse"] = {"root": "wrong-run"}
    with pytest.raises(ValueError):
        validate_spec(bad)
    bad = copy.deepcopy(spec)
    bad["cells"][0]["recovery_sha256"] = ""
    with pytest.raises(ValueError):
        validate_spec(bad)


def test_cell_config_preserves_recipe_and_separates_smoke_budget():
    spec = json.loads(Path("configs/object_selection/cycle_ramp_grid.json").read_text())
    recipe = json.loads(Path(spec["recipe"]).read_text())
    original = copy.deepcopy(recipe)
    cell = spec["cells"][-1]
    cfg = cell_config(recipe, cell)
    assert (cfg["slots"], cfg["alphabet"]) == (32, 64)
    assert cfg["predecessor_sha256"] == cell["checkpoint_sha256"]
    assert cfg["additional_updates"] == cfg["cycle_ramp_updates"] == 6000
    assert cfg["cycle_target_loss_ratio"] == 0.5
    smoke = cell_config(recipe, cell, smoke=True)
    assert smoke["additional_updates"] == 8 and smoke["joint_updates"] == 24008
    assert smoke["lr_schedule"]["warmup_updates"] == 2
    assert recipe == original and cfg["lr_schedule"]["warmup_updates"] == 300


def test_large_alphabet_html_preserves_original_symbol_colours():
    from scripts.analyse_selection_disentanglement import symbol_palette

    palette = symbol_palette(64)
    assert len(palette) == len(set(palette)) == 64
    assert palette[:8] == symbol_palette(8)
    assert symbol_palette(2) == palette[:2]
    assert palette[:2] == ["#7c3aed", "#0891b2"]
    for invalid in [1, 0, 8.0]:
        with pytest.raises(ValueError):
            symbol_palette(invalid)
