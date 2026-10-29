"""Preserve the requested checkpoint ages and original optimisation recipe."""

import pytest

from scripts.run_selection_grid3_ood_window import evaluation_ages, verify_replay_recipe


def test_window_has_all_fifteen_archived_ages():
    cfg = {
        "curve_start": 5000,
        "curve_interval": 100,
        "joint_updates": 6400,
        "snapshot_interval": 100,
    }
    assert evaluation_ages(cfg) == list(range(5000, 6401, 100))
    with pytest.raises(ValueError, match="final endpoint"):
        evaluation_ages(dict(cfg, curve_interval=300))
    with pytest.raises(ValueError, match="archived snapshot"):
        evaluation_ages(dict(cfg, snapshot_interval=500))


@pytest.mark.parametrize(
    "field,value", [("learning_rate", 0.002), ("seed", 1), ("joint_updates", 6500)]
)
def test_replay_rejects_optimisation_changes(field, value):
    original = {"learning_rate": 0.001, "seed": 0, "joint_updates": 6400, "save_interval": 500}
    replay = dict(
        original, save_interval=100, snapshot_interval=100, curve_start=5000, curve_interval=100
    )
    assert set(verify_replay_recipe(replay, original)) == {
        "save_interval",
        "snapshot_interval",
        "curve_start",
        "curve_interval",
    }
    with pytest.raises(ValueError, match="change training"):
        verify_replay_recipe(dict(replay, **{field: value}), original)
