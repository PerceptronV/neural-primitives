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


@pytest.mark.parametrize("defect", [None, "source", "budget", "complete"])
def test_recovery_preserves_total_budget_and_rejects_incompatible_state(tmp_path, defect):
    import torch

    sources = {"model.py": "fixed"}
    configs = {
        name: {"training": {"updates": 20}, "condition": name}
        for name in ("privileged_oracle", "direct_exemplar")
    }
    (tmp_path / "request.json").write_text(
        json.dumps({"sources": sources, "scene_manifest_sha256": "scenes", "configs": configs})
    )
    for name, config in configs.items():
        folder = tmp_path / name
        folder.mkdir()
        state = {
            "kind": "manipulation_training_state",
            "binding": {"sources": sources, "config": config},
            "update": 10,
            "pending": torch.tensor([1]),
            "elapsed_seconds": 5,
        }
        if defect == "source":
            state["binding"]["sources"] = {"model.py": "changed"}
        elif defect == "budget":
            state["binding"]["config"] = {**config, "training": {"updates": 30}}
        elif defect == "complete":
            state.update(update=20, pending=None)
        torch.save(state, folder / "training-state.pt")
    if defect:
        with pytest.raises(ValueError):
            runner.recovery_configs(tmp_path, sources, "scenes")
    else:
        recovered, records = runner.recovery_configs(tmp_path, sources, "scenes")
        for name, config in configs.items():
            assert {k: v for k, v in recovered[name].items() if k != "resume_from"} == config
            assert records[name]["update"] == 10
            assert Path(recovered[name]["resume_from"]).is_file()
