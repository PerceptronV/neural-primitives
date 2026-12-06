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


def test_runtime_guard_rejects_dereferenced_venv_even_if_versions_match():
    from scripts.meta_structure_train import assert_runtime

    expected = {
        "python_prefix": "/repo/.venv",
        "torch_version": "2.9.1",
        "torch_cuda_version": "12.8",
        "numpy_version": "2.3.1",
    }
    assert_runtime(expected, dict(expected))
    system = {**expected, "python_prefix": "/usr"}
    with pytest.raises(RuntimeError, match="Scientific runtime mismatch"):
        assert_runtime(expected, system)
    other_torch = {**expected, "torch_version": "2.7.0"}
    with pytest.raises(RuntimeError, match="Scientific runtime mismatch"):
        assert_runtime(expected, other_torch)


def test_acquisition_rejects_runtime_mismatch_before_reading_models(tmp_path):
    from scripts.meta_structure_train import runtime_identity
    from scripts.run_shape_teachability import check_binding

    runtime = runtime_identity()
    runtime["python_prefix"] = "/wrong/environment"
    (tmp_path / "config.json").write_text(json.dumps({"runtime_identity": runtime}))
    # There is deliberately no model/prepared file: fail on runtime identity first.
    with pytest.raises(RuntimeError, match="Acquisition runtime mismatch"):
        check_binding(tmp_path)
