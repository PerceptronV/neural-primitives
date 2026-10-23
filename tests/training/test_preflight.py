import json
import sys

import pytest

from language_regularisation.experiments.preflight import bounded_process, preflight_configuration


def test_preflight_keeps_the_full_inner_objective():
    config = {
        "regime": "acquisition",
        "outer_iterations": 2000,
        "outer_learners": 4,
        "model": {"width": 256},
        "training": {"updates": 128, "batch_size": 32, "checkpoints": [8, 32, 128]},
    }
    effective = preflight_configuration(config)
    assert effective["outer_iterations"] == 1 and config["outer_iterations"] == 2000
    assert effective["model"] == config["model"] and effective["training"] == config["training"]
    assert effective["outer_learners"] == 4
    with pytest.raises(ValueError):
        preflight_configuration({"regime": "joint"})


def test_bounded_child_records_completion_and_stops_on_time(tmp_path):
    completed = bounded_process(
        [sys.executable, "-c", 'print("done")'], tmp_path / "ok", memory_mib=128, wall_seconds=5
    )
    assert completed["status"] == "complete" and completed["returncode"] == 0
    limited = bounded_process(
        [sys.executable, "-c", "import time;time.sleep(10)"],
        tmp_path / "slow",
        memory_mib=128,
        wall_seconds=0.2,
        poll_seconds=0.02,
    )
    assert limited["status"] == "wall_limit" and limited["elapsed_seconds"] < 3
    assert json.loads((tmp_path / "slow" / "resource.json").read_text()) == limited


def test_bounded_child_stops_when_measured_rss_exceeds_budget(tmp_path):
    result = bounded_process(
        [sys.executable, "-c", "import time;x=bytearray(80*1024*1024);time.sleep(10)"],
        tmp_path / "large",
        memory_mib=40,
        wall_seconds=5,
        poll_seconds=0.02,
    )
    assert result["status"] == "memory_limit" and result["peak_rss_mib"] > 40
    assert result["elapsed_seconds"] < 3
