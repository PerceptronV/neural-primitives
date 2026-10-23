"""Migration never hides failed attempts or mixes different scientific sources."""

import hashlib
import json

import numpy as np
import pytest

from language_regularisation.data.manipulation.episodes import DemonstrationEpisode
from language_regularisation.data.manipulation.manifests import SPLITS, prepare_manifest
from language_regularisation.evaluation.manipulation.parallel_collection import (
    _inherit_prefix,
    _source_digest,
)


def prefix(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    declaration = prepare_manifest(
        source / "scene_manifest.json", {s: 2 for s in SPLITS}, seed=70000000
    )
    file = source / "source_snapshot" / "environments/manipulation/expert.py"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"frozen expert")
    hashes = {"environments/manipulation/expert.py": hashlib.sha256(file.read_bytes()).hexdigest()}
    (source / "source_hashes.json").write_text(json.dumps(hashes))
    digest = _source_digest(hashes)
    records = []
    for i, row in enumerate(declaration["splits"]["train"][:2]):
        success = i == 0
        scene = row["scene"]
        record = dict(
            row,
            scene_spec=scene,
            success=success,
            source_manifest_sha256=digest,
            scene_manifest_sha256=declaration["sha256"],
            split="train",
            family_id=scene["family_id"],
            category=[scene["target"][k] for k in ("colour", "size", "shape")],
        )
        record.pop("scene")
        file = source / ("episodes" if success else "failures") / f"{i:06d}.npz"
        DemonstrationEpisode(
            np.zeros((128, 128, 3), np.uint8),
            np.zeros((1, 128, 128, 3), np.uint8),
            np.zeros((1, 7), np.float32),
            np.zeros((1, 7), np.float32),
            record.copy(),
        ).save(file)
        record.update(
            episode_path=str(file.relative_to(source)),
            episode_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )
        records.append(record)
    (source / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    output = tmp_path / "output"
    output.mkdir()
    return source, output, declaration, hashes, records


def test_reuses_failed_and_successful_prefix_without_retry(tmp_path):
    source, output, declaration, hashes, rows = prefix(tmp_path)
    inherited = _inherit_prefix(source, output, declaration, "train", hashes)
    assert inherited == rows and [r["success"] for r in inherited] == [True, False]
    for row in rows:
        assert (output / row["episode_path"]).read_bytes() == (
            source / row["episode_path"]
        ).read_bytes()
    assert json.loads((output / "inheritance.json").read_text())["records"] == 2


@pytest.mark.parametrize("alteration", ["checksum", "source", "reorder", "incomplete", "parallel"])
def test_rejects_unsafe_inheritance(tmp_path, alteration):
    source, output, declaration, hashes, rows = prefix(tmp_path)
    if alteration == "checksum":
        (source / rows[1]["episode_path"]).write_bytes(b"corrupt failed episode")
    elif alteration == "source":
        hashes = {k: "changed" for k in hashes}
    elif alteration == "reorder":
        (source / "attempts.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in reversed(rows))
        )
    elif alteration == "incomplete":
        with (source / "attempts.jsonl").open("a") as f:
            f.write("{")
    else:
        (source / "attempt_records").mkdir()
        (source / "attempt_records" / "000002.json").write_text("{}")
    with pytest.raises(ValueError):
        _inherit_prefix(source, output, declaration, "train", hashes)
