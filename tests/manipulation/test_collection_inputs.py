"""The attempt ledger is the exact set of allowed behavioural-cloning inputs."""

import hashlib
import json

import numpy as np
import pytest

from language_regularisation.data.manipulation.episodes import DemonstrationEpisode
from language_regularisation.data.manipulation.manifests import SPLITS, prepare_manifest
from language_regularisation.experiments.manipulation_data import accepted_paths, verify_collection


def collection(tmp_path):
    declaration = prepare_manifest(
        tmp_path / "scene_manifest.json", {s: 2 for s in SPLITS}, seed=9000000
    )
    (tmp_path / "episodes").mkdir()
    rows = []
    for i, row in enumerate(declaration["splits"]["train"]):
        scene = row["scene"]
        path = tmp_path / "episodes" / f"{i}.npz"
        metadata = {
            "split": "train",
            "family_id": scene["family_id"],
            "success": True,
            "category": [scene["target"][k] for k in ("colour", "size", "shape")],
        }
        ep = DemonstrationEpisode(
            np.zeros((128, 128, 3), np.uint8),
            np.zeros((1, 128, 128, 3), np.uint8),
            np.zeros((1, 7), np.float32),
            np.zeros((1, 7), np.float32),
            metadata,
        )
        ep.save(path)
        rows.append(
            {
                "record_id": row["record_id"],
                "scene_spec": scene,
                "success": True,
                "scene_manifest_sha256": declaration["sha256"],
                "episode_path": str(path.relative_to(tmp_path)),
                "episode_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    (tmp_path / "attempts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "status": "collected",
                "split": "train",
                "final_tests_predeclared": True,
                "scene_manifest_sha256": declaration["sha256"],
            }
        )
    )
    return rows


def test_orphan_episode_is_rejected_before_loading(tmp_path):
    collection(tmp_path)
    verify_collection(tmp_path, "train")
    (tmp_path / "episodes" / "orphan.npz").write_bytes(b"untracked example")
    with pytest.raises(ValueError, match="accepted attempt ledger"):
        verify_collection(tmp_path, "train")


def test_duplicate_path_and_changed_scene_are_rejected(tmp_path):
    rows = collection(tmp_path)
    rows[1]["episode_path"] = rows[0]["episode_path"]
    rows[1]["episode_sha256"] = rows[0]["episode_sha256"]
    (tmp_path / "attempts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Repeated physical episode path"):
        verify_collection(tmp_path, "train")
    rows[0]["scene_spec"]["seed"] += 1
    (tmp_path / "attempts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="declared scene"):
        verify_collection(tmp_path, "train")


def test_failed_trajectory_is_verified_and_retained_but_never_loaded_for_bc(tmp_path):
    rows = collection(tmp_path)
    old = tmp_path / rows[0]["episode_path"]
    episode = DemonstrationEpisode.load(old)
    episode.metadata["success"] = False
    path = tmp_path / "failures" / old.name
    episode.save(path)
    old.unlink()
    rows[0].update(
        success=False,
        episode_path=str(path.relative_to(tmp_path)),
        episode_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (tmp_path / "attempts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    verify_collection(tmp_path, "train")
    assert accepted_paths(tmp_path) == sorted(
        tmp_path / row["episode_path"] for row in rows if row["success"]
    )
    path.write_bytes(b"changed failure")
    with pytest.raises(ValueError, match="checksum"):
        verify_collection(tmp_path, "train")


def test_successful_attempt_requires_its_demonstration(tmp_path):
    rows = collection(tmp_path)
    path = tmp_path / rows[0].pop("episode_path")
    path.unlink()
    rows[0].pop("episode_sha256")
    (tmp_path / "attempts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Successful"):
        verify_collection(tmp_path, "train")
