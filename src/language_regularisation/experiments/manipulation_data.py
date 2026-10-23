"""Lazy image records and family-safe acquisition splits for physical demonstrations."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from language_regularisation.common.provenance import seed_for
from language_regularisation.data.manipulation.episodes import (
    DemonstrationEpisode,
    ManipulationDataset,
    Normalisation,
)


def inspect_episode(path, *, require_success=True):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        count = len(data["actions"])
    if require_success and not metadata["success"]:
        raise ValueError("Failed expert episodes remain in the ledger, not successful BC inputs")
    return metadata, count


def normalisation_from_paths(paths):
    action_sum = np.zeros(7)
    action_sq = np.zeros(7)
    state_sum = np.zeros(7)
    state_sq = np.zeros(7)
    n = 0
    families = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            if meta["split"] != "train":
                raise ValueError("Normalisation requires training-only episodes")
            a = data["actions"].astype(np.float64)
            s = data["states"].astype(np.float64)
            action_sum += a.sum(0)
            action_sq += (a * a).sum(0)
            state_sum += s.sum(0)
            state_sq += (s * s).sum(0)
            n += len(a)
            families.add(meta["family_id"])
    if not n:
        raise ValueError("Empty fit allocation")
    am = action_sum / n
    sm = state_sum / n
    return Normalisation(
        am.astype("float32"),
        np.sqrt(np.maximum(action_sq / n - am * am, 0.0001)).astype("float32"),
        sm.astype("float32"),
        np.sqrt(np.maximum(state_sq / n - sm * sm, 0.0001)).astype("float32"),
        tuple(sorted(families)),
    )


class EpisodeCache:
    """LRU cache bounded by NumPy payload bytes; shared by one corpus's partitions.

    Metadata/Python overhead is additional. Keys keep normalisation and horizon
    distinct, and datasets retain their normalisation objects while cached.
    """

    def __init__(self, max_bytes):
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("Episode cache requires a positive integer byte budget")
        self.max_bytes = max_bytes
        self.bytes_used = 0
        self.hits = 0
        self.misses = 0
        self.entries = OrderedDict()

    def dataset(self, path, normalisation, horizon):
        key = (Path(path).resolve(), id(normalisation), horizon)
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][0]
        self.misses += 1
        episode = DemonstrationEpisode.load(path)
        dataset = ManipulationDataset([episode], horizon=horizon, normalisation=normalisation)
        size = sum(
            getattr(episode, field).nbytes for field in ("exemplar", "scenes", "states", "actions")
        )
        if size <= self.max_bytes:
            while self.bytes_used + size > self.max_bytes:
                _, (_, old_size) = self.entries.popitem(last=False)
                self.bytes_used -= old_size
            self.entries[key] = (dataset, size)
            self.bytes_used += size
        return dataset


class DemonstrationRecords:
    """Reads selected frames through a small episode cache; never stacks a corpus of images."""

    def __init__(
        self, paths, normalisation, partition, horizon=20, selection=None, *, episode_cache=None
    ):
        self.episode_cache = episode_cache
        self.paths = tuple(map(Path, paths))
        self.normalisation = normalisation
        self.partition = partition
        self.horizon = horizon
        self.metadata = []
        self.index = []
        ids = []
        tasks = []
        for i, path in enumerate(self.paths):
            meta, n = inspect_episode(path)
            self.metadata.append(meta)
            task = str(meta["category"])
            family = meta["family_id"]
            if partition in {"train_fit", "train_outer_query"} and meta["split"] != "train":
                raise ValueError("Training contains evaluation scenes")
            if (
                partition not in {"train_fit", "train_outer_query"}
                and family in normalisation.training_families
            ):
                raise ValueError("Scene family leakage")
            for t in range(n):
                self.index.append((i, t))
                ids.append(f"{family}/{path.name}::frame{t}")
                tasks.append(task)
        self.record_ids = tuple(ids)
        self.task_ids = tuple(tasks)
        self.example_ids = self.record_ids
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated demonstration frame identifiers")
        if selection is not None:
            self.index = [self.index[i] for i in selection]
            self.record_ids = tuple(ids[i] for i in selection)
            self.task_ids = tuple(tasks[i] for i in selection)
            self.example_ids = self.record_ids

    def __len__(self):
        return len(self.index)

    def assert_inner(self):
        if self.partition != "train_fit":
            raise ValueError("inner updates require train_fit")
        if len(set(self.task_ids)) < 2:
            raise ValueError("Acquisition requires multiple goal categories")

    @lru_cache(maxsize=2)  # noqa: B019 - at most two episode datasets are retained across all instances.
    def _small_dataset(self, index):
        return ManipulationDataset(
            [DemonstrationEpisode.load(self.paths[index])],
            horizon=self.horizon,
            normalisation=self.normalisation,
        )

    def _dataset(self, index):
        if self.episode_cache is None:
            return self._small_dataset(index)
        return self.episode_cache.dataset(self.paths[index], self.normalisation, self.horizon)

    def batch(self, indices, device="cpu"):
        if isinstance(indices, slice):
            indices = range(*indices.indices(len(self)))
        samples = [self._dataset(self.index[int(i)][0])[self.index[int(i)][1]] for i in indices]
        return {key: torch.stack([x[key] for x in samples]).to(device) for key in samples[0]}

    def subset(self, indices):
        # Retain the same underlying dataset objects and immutable identities.
        result = object.__new__(type(self))
        result.__dict__ = self.__dict__.copy()
        ids = list(map(int, indices))
        result.index = [self.index[i] for i in ids]
        result.record_ids = tuple(self.record_ids[i] for i in ids)
        result.task_ids = tuple(self.task_ids[i] for i in ids)
        result.example_ids = result.record_ids
        return result


def load_corpora(
    training_directory, validation_directory, *, horizon=20, split_seed=4101, episode_cache_bytes=0
):
    if type(episode_cache_bytes) is not int or episode_cache_bytes < 0:
        raise ValueError("Episode cache bytes must be a nonnegative integer")
    training_manifest = verify_collection(training_directory, "train")
    validation_manifest = verify_collection(validation_directory, "val_id")
    if training_manifest["scene_manifest_sha256"] != validation_manifest["scene_manifest_sha256"]:
        raise ValueError("Train and validation belong to different scene declarations")
    paths = accepted_paths(training_directory)
    val_paths = accepted_paths(validation_directory)
    if not paths or not val_paths:
        raise ValueError("Collected train and validation demonstrations are required")
    fit = []
    outer = []
    train_families = set()
    val_families = set()
    for path in paths:
        meta, _ = inspect_episode(path)
        family = meta["family_id"]
        train_families.add(family)
        (
            outer
            if seed_for("manipulation-acquisition-family", split_seed, family) % 10 == 0
            else fit
        ).append(path)
    for path in val_paths:
        meta, _ = inspect_episode(path)
        if meta["split"] != "val_id":
            raise ValueError("Validation corpus must be val_id")
        val_families.add(meta["family_id"])
    if train_families & val_families:
        raise ValueError("Scene families cross train and validation")
    if not fit or not outer:
        raise ValueError(
            "Collect more independent training families for 90/10 fit/outer allocation"
        )
    norm = normalisation_from_paths(fit)
    cache = EpisodeCache(episode_cache_bytes) if episode_cache_bytes else None
    return (
        DemonstrationRecords(fit, norm, "train_fit", horizon, episode_cache=cache),
        DemonstrationRecords(outer, norm, "train_outer_query", horizon, episode_cache=cache),
        DemonstrationRecords(val_paths, norm, "val_id", horizon, episode_cache=cache),
        norm,
    )


def verify_collection(directory, expected_split):
    from language_regularisation.data.manipulation.manifests import load_manifest

    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest["status"] != "collected"
        or manifest["split"] != expected_split
        or not manifest.get("final_tests_predeclared")
    ):
        raise ValueError(
            "Training requires a completed collection from predeclared complete scene manifests"
        )
    declaration = load_manifest(root / "scene_manifest.json")
    if declaration["sha256"] != manifest["scene_manifest_sha256"]:
        raise ValueError("Collection and scene declaration differ")
    declared = {row["record_id"]: row for row in declaration["splits"][expected_split]}
    expected = set(declared)
    observed = set()
    accepted = set()
    failed = set()
    successes = 0
    with (root / "attempts.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            identifier = record["record_id"]
            if identifier in observed:
                raise ValueError("Repeated physical attempt identity")
            observed.add(identifier)
            if identifier not in declared:
                raise ValueError("Undeclared physical attempt")
            scene = declared[identifier]["scene"]
            if (
                record.get("scene_spec") != scene
                or record.get("scene_manifest_sha256") != declaration["sha256"]
            ):
                raise ValueError("Physical attempt differs from declared scene")
            if type(record.get("success")) is not bool:
                raise ValueError("Physical attempt must declare a boolean success outcome")
            successes += int(record["success"])
            if record["success"] and not record.get("episode_path"):
                raise ValueError("Successful physical attempt must retain its demonstration")
            if record.get("episode_path"):
                path = (root / record["episode_path"]).resolve()
                folder = "episodes" if record["success"] else "failures"
                if path.parent != (root / folder).resolve() or path.suffix != ".npz":
                    raise ValueError(f"Physical episode path must be an immediate NPZ in {folder}")
                if path in accepted or path in failed:
                    raise ValueError("Repeated physical episode path")
                (accepted if record["success"] else failed).add(path)
                if hashlib.sha256(path.read_bytes()).hexdigest() != record["episode_sha256"]:
                    raise ValueError("Physical episode checksum mismatch")
                meta, _ = inspect_episode(path, require_success=False)
                if meta["success"] != record["success"]:
                    raise ValueError("Physical episode outcome differs from attempt ledger")
                if meta["family_id"] != scene["family_id"] or meta["split"] != expected_split:
                    raise ValueError("Physical episode metadata differs from declared scene")
                if tuple(meta["category"]) != tuple(
                    scene["target"][k] for k in ("colour", "size", "shape")
                ):
                    raise ValueError("Physical episode goal differs from declared scene")
    if observed != expected:
        raise ValueError("Physical attempt ledger is incomplete")
    actual = {path.resolve() for path in (root / "episodes").glob("*.npz")}
    if actual != accepted:
        raise ValueError("Physical episode files differ from accepted attempt ledger")
    actual_failures = {path.resolve() for path in (root / "failures").glob("*.npz")}
    if actual_failures != failed:
        raise ValueError("Retained failure files differ from attempt ledger")
    if (
        manifest.get("trajectory_attempts", len(observed)) != len(observed)
        or manifest.get("successful_episodes", successes) != successes
    ):
        raise ValueError("Collection summary counts differ from attempt ledger")
    return manifest


def accepted_paths(directory):
    """Load only ledger-listed episodes, after verify_collection has checked the exact set."""
    root = Path(directory)
    return sorted(
        root / row["episode_path"]
        for row in (json.loads(line) for line in (root / "attempts.jsonl").read_text().splitlines())
        if row.get("success") and row.get("episode_path")
    )


def collection_sha256(directory):
    """Bind both attempt hashes and summary provenance, including failed expert attempts."""
    root = Path(directory)
    digest = hashlib.sha256()
    for name in ("manifest.json", "attempts.jsonl", "scene_manifest.json"):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


class PrivilegedOracleRecords:
    """Explicit opt-in view that adds evaluator factors for the oracle upper bound."""

    def __init__(self, records):
        self.source = records

    def __getattr__(self, name):
        return getattr(self.source, name)

    def __len__(self):
        return len(self.source)

    def subset(self, indices):
        return type(self)(self.source.subset(indices))

    def batch(self, indices, device="cpu"):
        if isinstance(indices, slice):
            indices = range(*indices.indices(len(self)))
        indices = list(map(int, indices))
        batch = self.source.batch(indices, device)
        factors = [self.source.metadata[self.source.index[i][0]]["category"] for i in indices]
        return {**batch, "oracle_factors": torch.tensor(factors, dtype=torch.long, device=device)}
