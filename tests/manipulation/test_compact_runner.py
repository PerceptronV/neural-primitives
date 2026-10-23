"""Parallel evaluation cannot silently omit failures or mix checkpoints/sources."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

scripts = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("compact_runner", scripts / "run_cube_compact.py")
runner = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(scripts))
try:
    spec.loader.exec_module(runner)
finally:
    sys.path.remove(str(scripts))


def shards(tmp_path):
    ids = list(map(str, range(6)))
    paths = []
    for index in range(2):
        path = tmp_path / str(index)
        path.mkdir()
        rows = [{"record_id": i, "success": i != "0"} for i in ids[index::2]]
        freeze = {
            "checkpoint_sha256": "checkpoint",
            "source_manifest_sha256": "source",
            "shard_index": index,
            "shard_count": 2,
            "record_ids": ids[index::2],
        }
        (path / "freeze.json").write_text(json.dumps(freeze))
        (path / "summary.json").write_text(
            json.dumps({"trials": len(rows), "successes": sum(r["success"] for r in rows)})
        )
        (path / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        paths.append(path)
    return paths, ids


def test_merge_retains_failures_and_declared_order(tmp_path):
    paths, ids = shards(tmp_path)
    rows, score = runner.merge_shards(paths, ids, "checkpoint")
    assert [r["record_id"] for r in rows] == ids
    assert score["trials"] == 6 and score["successes"] == 5 and score["passed"]
    assert not rows[0]["success"]


@pytest.mark.parametrize("defect", ["missing", "duplicate", "foreign", "checkpoint", "source"])
def test_merge_rejects_missing_duplicate_foreign_or_mixed_provenance(tmp_path, defect):
    paths, ids = shards(tmp_path)
    path = paths[1]
    if defect in {"checkpoint", "source"}:
        freeze = json.loads((path / "freeze.json").read_text())
        freeze["checkpoint_sha256" if defect == "checkpoint" else "source_manifest_sha256"] = (
            "other"
        )
        (path / "freeze.json").write_text(json.dumps(freeze))
    else:
        rows = [json.loads(line) for line in (path / "trials.jsonl").read_text().splitlines()]
        if defect == "missing":
            rows.pop()
        elif defect == "duplicate":
            rows.append(rows[0])
        else:
            rows[0]["record_id"] = "other"
        (path / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError):
        runner.merge_shards(paths, ids, "checkpoint")
