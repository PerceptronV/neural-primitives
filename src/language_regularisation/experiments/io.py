"""Verified dataset reads and immutable, fully described experiment directories."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from language_regularisation.data.manifests import read_episodes
from language_regularisation.data.serialization import collate_episodes
from language_regularisation.training.core import TensorRecords


def read_manifest(directory):
    root = Path(directory)
    record = json.loads((root / "manifest.json").read_text())
    if record["status"] != "complete":
        raise ValueError("Dataset manifest is incomplete")
    return record


def verify_file(path, expected):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Dataset checksum mismatch: {path}")


def load_records(directory, partition, support_count=1, limit=None):
    root = Path(directory)
    manifest = read_manifest(root)
    learner = root / f"{partition}.jsonl"
    sidecar = root / f"{partition}.metadata.jsonl"
    for path in (learner, sidecar):
        verify_file(path, manifest["checksums"][path.name])
    import itertools

    episodes = list(itertools.islice(read_episodes(learner), limit))
    if any(episode.partition != partition for episode in episodes):
        raise ValueError("Episode partition differs from the requested dataset allocation")
    selected = {e.id for e in episodes}
    if len(selected) != len(episodes):
        raise ValueError("Duplicate learner episode identity")
    # Evaluator source is used only for grouping replicates; never a model input.
    tasks = {}
    metadata_ids = set()
    with sidecar.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in metadata_ids:
                raise ValueError("Duplicate evaluator task identity")
            metadata_ids.add(row["id"])
            if row["id"] in selected:
                tasks[row["id"]] = hashlib.sha256(row["canonical_source"].encode()).hexdigest()
    if len(tasks) != len(episodes):
        raise ValueError("Missing evaluator task identity")
    if limit is None and metadata_ids != selected:
        raise ValueError("Evaluator metadata and learner episode identities differ")
    ids = []
    task_ids = []
    example_ids = []
    for episode in episodes:
        for i in range(len(episode.query)):
            ids.append(f"{episode.id}::q{i}")
            task_ids.append(tasks[episode.id])
            example_ids.append(
                hashlib.sha256(
                    json.dumps([tasks[episode.id], episode.query[i].x], sort_keys=True).encode()
                ).hexdigest()
            )
    return TensorRecords(
        collate_episodes(episodes, support_count),
        tuple(ids),
        tuple(task_ids),
        partition,
        example_ids=tuple(example_ids),
    )


def new_run(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError("Run directory must be new; no silent overwrite or resume")
    path.mkdir(parents=True, exist_ok=True)
    return path
