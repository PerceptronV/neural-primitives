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


def test_full_window_includes_zero_and_all_sixty_four_snapshots():
    cfg = {"curve_start": 0, "curve_interval": 100, "joint_updates": 6400, "snapshot_interval": 100}
    assert evaluation_ages(cfg) == list(range(0, 6401, 100))
    with pytest.raises(ValueError, match="Non-negative"):
        evaluation_ages(dict(cfg, curve_start=-100))
    with pytest.raises(ValueError, match="positive"):
        evaluation_ages(dict(cfg, snapshot_interval=0))


def test_initial_reconstruction_requires_recorded_hashes():
    from experiments.object_selection.cycle_experiment import fresh_models
    from language_regularisation.common.provenance import module_hash
    from scripts.run_selection_grid3_ood_window import reconstruct_initial

    cfg = {"seed": 0, "slots": 16, "alphabet": 8}
    p, c = fresh_models(cfg, "cpu")
    recorded = {"producer_hash": module_hash(p), "consumer_hash": module_hash(c)}
    reconstructed = reconstruct_initial(cfg, recorded, "cpu")
    assert tuple(map(module_hash, reconstructed)) == (
        recorded["producer_hash"],
        recorded["consumer_hash"],
    )
    with pytest.raises(ValueError, match="hashes differ"):
        reconstruct_initial(cfg, dict(recorded, consumer_hash="wrong"), "cpu")
