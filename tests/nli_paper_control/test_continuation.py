import copy
import json
from pathlib import Path

import pytest
import torch

from experiments.nli_paper_control.continue_hardening import (
    restore_state,
    validate,
    validate_cohort,
)
from experiments.nli_paper_control.model import temperatures
from language_regularisation.training.core import BatchSchedule

CONFIGS = Path(__file__).resolve().parents[2] / "configs/nli_paper_control/hardening_continuation"


def cohort():
    return [
        json.loads((CONFIGS / f"{name}_hardening.json").read_text())
        for name in ("program", "state", "all")
    ]


def test_matched_quadrants_and_endpoint_schedules():
    configs = cohort()
    validate_cohort(configs)
    for c, ends in zip(configs, ((0.1, 0.5), (0.5, 0.1), (0.1, 0.1))):
        assert temperatures(c["annealing"], 0) == {"producer": 0.5, "interpreter": 0.5}
        assert temperatures(c["annealing"], 1) == {"producer": 0.5, "interpreter": 0.5}
        assert temperatures(c["annealing"], 100000) == dict(zip(("producer", "interpreter"), ends))
        middle = temperatures(c["annealing"], 50000)
        for name, end in zip(("producer", "interpreter"), ends):
            assert end <= middle[name] <= 0.5
    validate(json.loads((CONFIGS / "none_hardening.json").read_text()))


@pytest.mark.parametrize("change", ["duplicate", "gpu", "parent", "lr", "budget", "normalisation"])
def test_rejects_unmatched_cohort(change):
    configs = cohort()
    if change == "duplicate":
        configs[2] = copy.deepcopy(configs[0])
    elif change == "gpu":
        configs[2]["gpu_uuid"] = "foreign"
    elif change == "parent":
        configs[2]["parent_state"] = "foreign"
    elif change == "lr":
        configs[2]["learning_rate"] *= 2
    elif change == "budget":
        for c in configs:
            c["updates"] = 50000
    else:
        configs[2]["score_normalisation"]["scale"] = 2
    with pytest.raises(ValueError):
        validate_cohort(configs)


@pytest.mark.parametrize(
    "change", ["negative", "hard_state", "hard_program", "no_noise", "shape", "horizon"]
)
def test_rejects_wrong_training_semantics(change):
    c = cohort()[0]
    if change == "negative":
        c["annealing"]["interpreter"]["end"] = -0.1
    elif change == "hard_state":
        c["model"]["categorical_state"] = "hard"
    elif change == "hard_program":
        c["model"]["channel"] = "discrete"
    elif change == "no_noise":
        c["model"]["sample_relaxed"] = False
    elif change == "shape":
        c["model"]["program_length"] = 8
    else:
        c["annealing"]["steps"] = 20
    with pytest.raises(ValueError):
        validate(c)


def test_adam_sampler_and_rng_recovery_reproduces_next_update_exactly():
    torch.manual_seed(37)
    g = torch.nn.Linear(3, 4)
    d = torch.nn.Linear(4, 2)
    opt = torch.optim.Adam(list(g.parameters()) + list(d.parameters()), lr=0.02)
    sampler = BatchSchedule(7, 5, 41)

    def step(g, d, opt, sampler):
        idx = sampler.next()
        x = torch.randn(5, 3) + idx[:, None]
        y = torch.randn(5, 2)
        opt.zero_grad()
        loss = (d(g(x)) - y).square().mean()
        loss.backward()
        opt.step()
        return idx, loss.detach(), copy.deepcopy((g.state_dict(), d.state_dict(), opt.state_dict()))

    step(g, d, opt, sampler)
    saved = copy.deepcopy(
        {
            "producer": g.state_dict(),
            "consumer": d.state_dict(),
            "optimiser": opt.state_dict(),
            "sampler_rng": sampler.rng.get_state(),
            "sampler_order": sampler.order,
            "sampler_offset": sampler.offset,
            "torch_rng": torch.get_rng_state(),
        }
    )
    expected = step(g, d, opt, sampler)
    g2 = torch.nn.Linear(3, 4)
    d2 = torch.nn.Linear(4, 2)
    opt2 = torch.optim.Adam(list(g2.parameters()) + list(d2.parameters()), lr=0.99)
    sampler2 = BatchSchedule(7, 5, 999)
    restore_state(saved, g2, d2, opt2, sampler2, "cpu")
    actual = step(g2, d2, opt2, sampler2)
    assert torch.equal(expected[0], actual[0]) and torch.equal(expected[1], actual[1])
    for left, right in zip(expected[2][:2], actual[2][:2]):
        for key in left:
            assert torch.equal(left[key], right[key])
    assert expected[2][2]["param_groups"] == actual[2][2]["param_groups"]
    for key, state in expected[2][2]["state"].items():
        for name, value in state.items():
            assert torch.equal(value, actual[2][2]["state"][key][name])


def test_parent_guard_expands_defaults_but_rejects_recipe_drift(tmp_path):
    from dataclasses import asdict

    from experiments.nli_paper_control.continue_hardening import load_parent
    from experiments.nli_paper_control.data import checksum
    from language_regularisation.models.symbolic import SymbolicConfig

    config = cohort()[0]
    config["parent_state"] = str(tmp_path / "parent.pt")
    parent = {
        "update": 100000,
        "runtime_temperatures": {"producer": 0.5, "interpreter": 0.5},
        "data_manifest_sha256": "manifest",
        "model_config": asdict(SymbolicConfig(**config["model"])),
        "config": copy.deepcopy(config),
        "source_hashes": {},
    }
    torch.save(parent, config["parent_state"])
    request = {
        "parent_sha256": checksum(config["parent_state"]),
        "data_manifest_sha256": "manifest",
    }
    assert load_parent(config, request)["update"] == 100000
    config["learning_rate"] *= 2
    with pytest.raises(ValueError, match="recipe change"):
        load_parent(config, request)


def test_cohort_launch_rejects_foreign_gpu_process_before_writing(tmp_path, monkeypatch):
    from experiments.nli_paper_control import continue_hardening as runner

    config = cohort()[0]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(
        runner.subprocess, "check_output", lambda *a, **k: f"{config['gpu_uuid']}, 123\n"
    )
    with pytest.raises(RuntimeError, match="outside this authorised cohort"):
        runner.launch(path, tmp_path / "data", tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_only_unchanged_imported_run_helpers_are_accepted(tmp_path, monkeypatch):
    from dataclasses import asdict

    from experiments.nli_paper_control import continue_hardening as runner
    from experiments.nli_paper_control.data import checksum
    from language_regularisation.models.symbolic import SymbolicConfig

    config = cohort()[0]
    config["parent_state"] = str(tmp_path / "parent.pt")
    name = "experiments/nli_paper_control/run.py"
    old = tmp_path / "source" / name
    old.parent.mkdir(parents=True)
    old.write_text("import os\ndef snapshot():\n    return 1\ndef training():\n    return 1\n")
    current = tmp_path / "current" / name
    current.parent.mkdir(parents=True)
    current.write_text("import os\ndef snapshot():\n    return 1\ndef training():\n    return 2\n")
    monkeypatch.setattr(runner.run, "ROOT", tmp_path / "current")
    parent = {
        "update": 100000,
        "runtime_temperatures": {"producer": 0.5, "interpreter": 0.5},
        "data_manifest_sha256": "manifest",
        "model_config": asdict(SymbolicConfig(**config["model"])),
        "config": copy.deepcopy(config),
        "source_hashes": {name: checksum(old)},
    }
    torch.save(parent, config["parent_state"])
    request = {
        "parent_sha256": checksum(config["parent_state"]),
        "data_manifest_sha256": "manifest",
    }
    assert runner.load_parent(config, request)["update"] == 100000
    current.write_text("import os\ndef snapshot():\n    return 3\ndef training():\n    return 2\n")
    with pytest.raises(ValueError, match="Imported run helpers differ"):
        runner.load_parent(config, request)


def test_shared_cohort_lock_read_write_mode_and_exclusive_exclusion(tmp_path):
    import fcntl

    lock = tmp_path / "cohort.lock"
    with lock.open("a+") as supervisor, lock.open("a+") as worker, lock.open("a+") as foreign:
        fcntl.flock(supervisor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(supervisor, fcntl.LOCK_SH)
        fcntl.flock(worker, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            fcntl.flock(foreign, fcntl.LOCK_EX | fcntl.LOCK_NB)
