"""Queue the fixed adaptive bijection follow-up strictly after all45 primary/control cells."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from experiments.object_selection.data import digest
from language_regularisation.common.provenance import write_json
from scripts.meta_structure_learned_bijection import prepare
from scripts.meta_structure_train import runtime
from scripts.run_shape_teachability import check_binding

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    runtime()
    top = a.output.resolve()
    top.mkdir(exist_ok=False, parents=True)
    cfg = read(a.config)
    primaries = [
        ROOT / "runs/meta-structure-anchor-20261203-v2",
        ROOT / "runs/meta-structure-anchor-parent-seed1-20261203-v1",
    ]
    randoms = [
        ROOT / "runs/meta-structure-bijection-20261203-v1",
        ROOT / "runs/meta-structure-bijection-parent1-20261203-v1",
    ]
    protocol = {
        "primary_campaigns": list(map(str, primaries)),
        "random_controls": list(map(str, randoms)),
        "required_prior_cells": 45,
        "scope": "Adaptive fixed two-parent learned-bijection follow-up; full training starts only after45primary+random-control cells and their acquisition audits complete. No tuning or endpoint/seed selection. Final128outerupdate map for eachparent, then3freshD learningcurves.",
    }
    write_json(top / "protocol.json", protocol)
    shutil.copy2(__file__, top / "controller.py.txt")
    shutil.copy2(ROOT / "scripts/meta_structure_learned_report.py", top / "reporter.py")
    for parent in [0, 1]:
        local = dict(cfg)
        local["experiment"] = f"meta-structure-learned-bijection-parent{parent}-20261203-v1"
        original = read(primaries[parent] / "config.json")
        local["parent"] = original["parent"]
        local["parent_sha256"] = original["parent_sha256"]
        local["baseline_acquisition"] = str(primaries[parent] / "acquisition")
        config = top / f"parent{parent}-config.json"
        write_json(config, local)
        prepare(config, top / f"parent{parent}")
    write_json(
        top / "binding.json",
        {
            "controller_sha256": digest(top / "controller.py.txt"),
            "reporter_sha256": digest(top / "reporter.py"),
            "parent_bindings": {str(i): digest(top / f"parent{i}/binding.json") for i in [0, 1]},
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        },
    )

    def env_for(parent):
        source = top / f"parent{parent}/source"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(source) + ":" + str(source / "src")
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        return env

    def start(parent, command, label):
        handle = (top / f"{label}.log").open("w")
        proc = subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env_for(parent),
            cwd=top,
            start_new_session=True,
        )
        return proc, handle

    def wait_workers(jobs, stage):
        while jobs:
            for key, (proc, handle) in list(jobs.items()):
                code = proc.poll()
                if code is not None:
                    handle.close()
                    if code != 0:
                        raise RuntimeError(f"{stage}/{key} failed; all evidence retained")
                    del jobs[key]
            write_json(
                top / "status.json",
                {
                    "stage": stage,
                    "pid": os.getpid(),
                    "active": {str(k): p.pid for k, (p, _) in jobs.items()},
                },
            )
            if jobs:
                time.sleep(10)

    try:
        sources = [p / "acquisition" for p in primaries] + randoms
        while not all(
            (s / "verification.json").exists() and read(s / "verification.json")["passed"]
            for s in sources
        ):
            for s in sources:
                state = read(s / "status.json")
                if state["stage"] == "failed":
                    raise RuntimeError(f"Prior campaign failed: {s}")
            write_json(
                top / "status.json", {"stage": "waiting_all45_primary_cells", "pid": os.getpid()}
            )
            time.sleep(10)
        count = 0
        for s in sources:
            check_binding(s)
            base = read(s / "config.json")
            for label in base["conditions"]:
                for seed in base["consumer_seeds"]:
                    assert (
                        read(s / "learners" / f"{label}-{seed}" / "status.json")["stage"]
                        == "complete"
                    )
                    count += 1
        assert count == 45
        write_json(
            top / "prior-completion-gate.json",
            {
                "passed": True,
                "complete_cells": count,
                "time_unix": time.time(),
                "verifications": {str(s): digest(s / "verification.json") for s in sources},
            },
        )
        jobs = {}
        for parent in [0, 1]:
            run = top / f"parent{parent}"
            command = [
                sys.executable,
                str(run / "source/scripts/meta_structure_learned_bijection.py"),
                "train",
                "--output",
                str(run),
                "--device",
                a.device,
            ]
            jobs[parent] = start(parent, command, f"train-parent{parent}")
        wait_workers(jobs, "parallel_training")
        for parent in [0, 1]:
            run = top / f"parent{parent}"
            assert read(run / "training-verification.json")["passed"]
            frozen = read(run / "config.json")
            spec = {
                "experiment": f"learned-bijection-parent{parent}-assessment",
                "source": str(primaries[parent] / "acquisition"),
                "base_conditions": ["original"],
                "condition_suffix": "learned",
                "permutation_file": str(run / "permutation.json"),
                "permutation_sha256": digest(run / "permutation.json"),
                "permutation_seed": None,
                "consumer_seeds": frozen["assessment_seeds"],
                "updates": frozen["assessment_updates"],
                "batch_size": frozen["assessment_batch"],
                "checkpoints": frozen["assessment_ages"],
                "runtime_identity": frozen["runtime_identity"],
                "upgrade_binding_guard_only": True,
                "selection": "Fixed final128 training-only meta updates; no checkpoint/seed/assessment selection",
                "scope": "Exact information-preserving learnt whole-message recoding after frozenG0. Every training forward hard and bijective; soft Sinkhorn only surrogate gradient. Semantic factor labels excluded from training.",
            }
            config = run / "acquisition-config.json"
            write_json(config, spec)
            command = [
                sys.executable,
                str(run / "source/scripts/meta_structure_bijection.py"),
                "prepare",
                "--config",
                str(config),
                "--output",
                str(run / "acquisition"),
            ]
            wait_workers(
                {parent: start(parent, command, f"prepare-acquisition-parent{parent}")},
                "assessment_preparation",
            )
        for seed in cfg["assessment_seeds"]:
            jobs = {}
            for parent in [0, 1]:
                acq = top / f"parent{parent}/acquisition"
                command = [
                    sys.executable,
                    str(acq / "source/scripts/run_shape_teachability.py"),
                    "worker",
                    "--output",
                    str(acq),
                    "--condition",
                    "original_learned",
                    "--seed",
                    str(seed),
                    "--device",
                    a.device,
                ]
                # Use the acquisition's bound runtime/helper, not any mutable root source.
                handle = (top / f"assess-parent{parent}-{seed}.log").open("w")
                env = env_for(parent)
                env["PYTHONPATH"] = str(acq / "source") + ":" + str(acq / "source/src")
                proc = subprocess.Popen(
                    command,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=top,
                    start_new_session=True,
                )
                jobs[parent] = (proc, handle)
            wait_workers(jobs, f"assessment_seed_{seed}")
        wait_workers(
            {
                0: start(
                    0, [sys.executable, str(top / "reporter.py"), "--output", str(top)], "report"
                )
            },
            "final_report",
        )
        assert read(top / "report/verification.json")["passed"]
        write_json(top / "status.json", {"stage": "complete", "pid": os.getpid()})
    except BaseException as error:
        write_json(
            top / "status.json",
            {
                "stage": "failed",
                "pid": os.getpid(),
                "error": repr(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
