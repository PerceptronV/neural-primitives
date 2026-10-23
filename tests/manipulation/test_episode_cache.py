"""Cache eviction, exact episode-safe batches, and normalisation isolation."""

import numpy as np
import pytest
import torch

from language_regularisation.data.manipulation.episodes import DemonstrationEpisode, Normalisation
from language_regularisation.experiments.manipulation_data import DemonstrationRecords, EpisodeCache


def fixtures(tmp_path):
    paths = []
    rng = np.random.default_rng(123)
    for i in range(3):
        path = tmp_path / f"{i}.npz"
        episode = DemonstrationEpisode(
            rng.integers(0, 256, (128, 128, 3), dtype=np.uint8),
            rng.integers(0, 256, (3, 128, 128, 3), dtype=np.uint8),
            rng.normal(size=(3, 7)).astype("float32"),
            rng.normal(size=(3, 7)).astype("float32"),
            {"family_id": f"f{i}", "split": "train", "success": True, "category": [i, 0, 0]},
        )
        episode.save(path)
        paths.append(path)
    norm = Normalisation(np.zeros(7), np.ones(7), np.zeros(7), np.ones(7), ("f0", "f1", "f2"))
    size = sum(getattr(episode, k).nbytes for k in ("exemplar", "scenes", "states", "actions"))
    return paths, norm, size


def test_cached_batches_are_exact_across_eviction_subset_and_padded_end(tmp_path):
    paths, norm, size = fixtures(tmp_path)
    cache = EpisodeCache(2 * size)
    old = DemonstrationRecords(paths, norm, "train_fit", horizon=4)
    new = DemonstrationRecords(paths, norm, "train_fit", horizon=4, episode_cache=cache)
    for indices in ([2, 4, 8, 0], [7, 3, 0, 2], [0, 0, 1]):
        a, b = old.batch(indices), new.batch(indices)
        assert all(torch.equal(a[k], b[k]) for k in a)
        assert cache.bytes_used <= cache.max_bytes
    subset = new.subset([8, 0, 5])
    assert subset.episode_cache is cache
    assert all(torch.equal(old.batch([8, 0, 5])[k], subset.batch(slice(0, 3))[k]) for k in a)
    assert old.record_ids == new.record_ids and old.task_ids == new.task_ids
    assert cache.hits > 0 and cache.misses > 2


def test_cache_isolates_normalisation_and_horizon(tmp_path):
    paths, norm, size = fixtures(tmp_path)
    cache = EpisodeCache(4 * size)
    other = Normalisation(np.ones(7), np.ones(7), np.ones(7), np.ones(7), norm.training_families)
    first = cache.dataset(paths[0], norm, 2)
    assert cache.dataset(paths[0], norm, 2) is first
    changed = cache.dataset(paths[0], other, 2)
    assert not torch.equal(first[0]["state"], changed[0]["state"])
    assert cache.dataset(paths[0], norm, 4).horizon == 4
    assert len(cache.entries) == 3


def test_oversized_episode_not_retained_and_budget_validated(tmp_path):
    paths, norm, size = fixtures(tmp_path)
    cache = EpisodeCache(size - 1)
    cache.dataset(paths[0], norm, 2)
    assert cache.bytes_used == 0 and not cache.entries
    for value in (0, -1, 0.5, True):
        with pytest.raises(ValueError):
            EpisodeCache(value)
