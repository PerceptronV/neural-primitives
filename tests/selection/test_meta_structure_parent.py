import copy
import json

import pytest

from experiments.object_selection.data import digest
from scripts.meta_structure_train import assessment_config
from scripts.run_shape_teachability import check_original_resident


def test_independent_parent_cannot_silently_bind_historical_seed(tmp_path):
    parent = tmp_path / "parent-seed1.pt"
    parent.write_bytes(b"independent-parent")
    trained = tmp_path / "training/meta_0"
    trained.mkdir(parents=True)
    (trained / "checkpoint.pt").write_bytes(b"trained-generator")
    (trained / "status.json").write_text(json.dumps({"stage": "complete"}))
    cfg = {
        "parent": str(parent),
        "parent_sha256": digest(parent),
        "experiment": "test",
        "outer_seeds": [0],
        "conditions": ["meta"],
        "assessment_seeds": [3100],
        "assessment_updates": 16384,
        "assessment_ages": [0, 16384],
        "assessment_batch": 16,
    }
    old = {"conditions": {"original": {"checkpoint": str(tmp_path / "other-parent.pt")}}}
    with pytest.raises(ValueError, match="explicit expected_parent"):
        assessment_config(cfg, tmp_path, old)
    cfg["expected_parent_resident_id"] = 0.91
    new = assessment_config(cfg, tmp_path, old)
    assert new["conditions"]["original"] == {"checkpoint": str(parent), "sha256": digest(parent)}
    assert new["expected_original_resident_id"] == 0.91
    assert new["conditions"]["meta_0"]["sha256"] == digest(trained / "checkpoint.pt")
    bad = copy.deepcopy(cfg)
    bad["parent_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="hash mismatch"):
        assessment_config(bad, tmp_path, old)


def test_original_resident_replay_checks_explicit_parent_and_retains_old_default():
    check_original_resident(5810 / 5824, {})
    check_original_resident(0.91, {"expected_original_resident_id": 0.91})
    with pytest.raises(RuntimeError, match="failed replay"):
        check_original_resident(0.91, {})
    with pytest.raises(RuntimeError, match="failed replay"):
        check_original_resident(5810 / 5824, {"expected_original_resident_id": 0.91})
    with pytest.raises(RuntimeError, match="Non-finite"):
        check_original_resident(float("nan"), {"expected_original_resident_id": 0.91})
