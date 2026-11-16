import copy
import json
from unittest.mock import patch

import pytest

from experiments.nli_paper_control import sweep


def configs():
    return [json.loads(path.read_text()) for path in sorted(
        (sweep.run.ROOT / "configs/nli_paper_control/product2048").glob("*.json"))]


def test_four_product2048_configs_match_baseline_and_budget():
    values = configs()
    sweep.validate_configs(values)
    assert {(c["model"]["program_length"], c["model"]["alphabet_size"]) for c in values} == {
        (8, 256), (16, 128), (32, 64), (64, 32)}
    baseline = json.loads((sweep.run.ROOT / "configs/nli_paper_control/compose_4x16_gumbel_temp05_v5.json").read_text())
    for c in values:
        for key in ("seed", "updates", "batch_size", "annealing", "validation_condition", "learning_rate", "reuse_weight"):
            assert c[key] == baseline[key]


@pytest.mark.parametrize("change", ["duplicate", "product", "budget", "annealing"])
def test_sweep_rejects_unmatched_or_duplicate_experiments(change):
    values = copy.deepcopy(configs())
    if change == "duplicate":
        values[0] = values[1]
    elif change == "product":
        values[0]["model"]["alphabet_size"] += 1
    elif change == "budget":
        values[0]["batch_size"] //= 2
    else:
        values[0]["annealing"]["interpreter"]["end"] = .1
    with pytest.raises(ValueError):
        sweep.validate_configs(values)


def test_preflight_rejects_failed_or_foreign_runs(tmp_path):
    c = configs()[0]
    request = {"config": dict(c, updates=20, validation_interval=10, progress_interval=5, preflight_only=True),
               "data_manifest_sha256": "manifest", "source_hashes": {}}
    sweep.write_json(tmp_path / "request.json", request)
    sweep.write_json(tmp_path / "status.json", {"status": "failed", "updates": 20})
    sweep.write_json(tmp_path / "exit.json", {"exit_code": 1})
    with pytest.raises(ValueError, match="successfully"):
        sweep.verify_preflight(tmp_path, c, "manifest")
    with pytest.raises(ValueError, match="mismatch"):
        sweep.verify_preflight(tmp_path, c, "foreign")


def test_dead_worker_without_terminal_record_is_censored_failure(tmp_path):
    with patch.object(sweep, "alive", return_value=False):
        state, error = sweep.terminal_state(tmp_path, 123)
    assert state == "failed" and "censored" in error
    assert not (tmp_path / "exit.json").exists()


def test_terminal_success_requires_checkpoint_integrity(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    sweep.write_json(tmp_path / "exit.json", {"exit_code": 0})
    sweep.write_json(tmp_path / "status.json", {
        "status": "complete", "checkpoint_sha256": sweep.checksum(checkpoint)})
    assert sweep.terminal_state(tmp_path, 123) == ("complete", None)
    checkpoint.write_bytes(b"changed")
    assert sweep.terminal_state(tmp_path, 123)[0] == "failed"


def test_scheduler_failure_stops_pending_jobs_but_monitors_active_workers(tmp_path):
    jobs = [{"name": "broken", "state": "running", "pid": 123, "gpu_uuid": "a"},
            {"name": "active", "state": "running", "pid": 456, "gpu_uuid": "b"},
            {"name": "pending", "state": "pending", "gpu_uuid": "a"}]
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text("{}")
    sweep.write_json(tmp_path / "request.json", {
        "jobs": jobs, "source_hashes": {}, "data": str(data),
        "data_manifest_sha256": sweep.checksum(data / "manifest.json")})
    with patch.object(sweep, "terminal_state", side_effect=[("failed", "dead"), ("running", None), ("complete", None)]), \
         patch.object(sweep.time, "sleep"), patch.object(sweep.run, "launch") as launch:
        sweep.worker(tmp_path)
    launch.assert_not_called()
    status = sweep.read(tmp_path / "status.json")
    assert status["status"] == "failed"
    assert [j["state"] for j in status["jobs"]] == ["failed", "complete", "pending"]
    assert sweep.read(tmp_path / "exit.json")["exit_code"] == 1
