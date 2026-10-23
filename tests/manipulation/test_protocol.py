import numpy as np
import pytest

from language_regularisation.data.manipulation.categories import (
    Category,
    categories,
    in_corner,
    vertices,
)
from language_regularisation.data.manipulation.episodes import (
    DemonstrationEpisode,
    ManipulationDataset,
    fit_normalisation,
)
from language_regularisation.data.manipulation.scenes import sample_scene


def test_composition_and_scene_guards():
    assert len(categories("train")) == 56 and len(categories("ood")) == 8
    for seed in range(24):
        scene = sample_scene(seed, split="train", count=4)
        assert all(not in_corner(o.category) for o in scene.objects)
        assert sum(o.category == scene.target for o in scene.objects) == 1
        assert scene.family_id == sample_scene(seed, split="train", count=4).family_id
    bad = Category(2, 2, 2)
    with pytest.raises(ValueError):
        sample_scene(0, split="train", target=bad)
    with pytest.raises(ValueError):
        Category(4, 0, 0)


def test_circumscribed_diameter_is_shared():
    for shape in range(1, 4):
        points = vertices(shape, 0.05)
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), 0.025, atol=1e-12)


def episode(split="train", family="x"):
    return DemonstrationEpisode(
        np.zeros((128, 128, 3), np.uint8),
        np.zeros((3, 128, 128, 3), np.uint8),
        np.ones((3, 7), np.float32),
        np.arange(21, dtype=np.float32).reshape(3, 7),
        {"split": split, "family_id": family, "success": True},
    )


def test_chunks_cannot_cross_episode_and_stats_are_training_only():
    ep = episode()
    stats = fit_normalisation([ep])
    ds = ManipulationDataset([ep], horizon=20, normalisation=stats)
    item = ds[2]
    assert item["valid_mask"].sum() == 1
    np.testing.assert_allclose(
        item["actions"][0].numpy(), (ep.actions[2] - stats.action_mean) / stats.action_std
    )
    assert item["state"].shape == (7,) and item["scene"].shape == (3, 128, 128)
    with pytest.raises(ValueError):
        fit_normalisation([episode("val_id")])
    with pytest.raises(ValueError):
        ManipulationDataset([ep, episode("val_id")], normalisation=stats)


def test_all_scene_manifests_precede_collection_and_reject_tampering(tmp_path):
    import json

    from language_regularisation.data.manipulation.manifests import (
        SPLITS,
        load_manifest,
        prepare_manifest,
    )

    path = tmp_path / "scenes.json"
    prepared = prepare_manifest(path, {split: 2 for split in SPLITS}, seed=99000000)
    assert prepared == load_manifest(path)
    sets = [{row["scene"]["family_id"] for row in prepared["splits"][split]} for split in SPLITS]
    assert sum(map(len, sets)) == len(set.union(*sets))
    bad = json.loads(path.read_text())
    bad["splits"]["test_id"][0]["scene"]["seed"] += 1
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_manifest(path)


def test_direct_scene_construction_cannot_bypass_split_rules():
    from dataclasses import replace

    scene = sample_scene(5, count=2)
    with pytest.raises(ValueError):
        replace(scene, split="unknown").validate()
    with pytest.raises(ValueError):
        replace(scene, split="ood_hard").validate()
