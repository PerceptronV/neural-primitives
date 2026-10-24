"""Matched single-seed sampling continuations, full audits, then fixed-checkpoint OOD."""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest
from language_regularisation.common.provenance import write_json


def audit(path, manifest, settings):
    report = json.loads((path / "training.json").read_text())
    assert json.loads((path / "status.json").read_text())["stage"] == "complete"
    saved = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=False)
    recovery = torch.load(path / "recovery.pt", map_location="cpu", weights_only=False)
    request = json.loads((path / "request.json").read_text())
    assert saved["binding"] == recovery["binding"] == request
    for relative, expected in request["sources"].items():
        assert digest(relative) == digest(path / "sources" / relative) == expected
    total = settings["inherited_updates"] + settings["updates"]
    assert report["selected_update"] == recovery["total_update"] == total
    assert recovery["additional_update"] == settings["updates"]
    assert len(recovery["optimiser"]["state"]) == 26
    assert all(int(v["step"]) == total for v in recovery["optimiser"]["state"].values())
    assert all(v["lr"] == settings["learning_rate"] for v in recovery["optimiser"]["param_groups"])
    for name in ("producer", "consumer"):
        assert all(torch.equal(t, recovery[name][k]) for k, t in saved[name].items())
    assert len(recovery["gradient_probes"]) == 14
    assert all(v["all_gradients_finite"] for v in recovery["gradient_probes"])
    counts = report["target_counts"]
    assert len(counts) == 56 and set(counts.values()) == {14040}
    assert counts == recovery["sampler"]["target_counts"]
    rows = manifest["splits"]["val_id"]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) == 5824
    assert json.loads((path / "validation-records.json").read_text()) == ids
    t = np.load(path / "validation-trials.npz")
    targets = np.asarray([r["target"] for r in rows])
    assert np.array_equal(t["target"], targets)
    for name in ("identity", "no_code"):
        correct = t[f"{name}_predicted"] == targets
        assert np.array_equal(correct, t[f"{name}_correct"])
        assert int(correct.sum()) == report[name]["correct"]
    assert report["target_sequence_sha256"] == recovery["target_sequence_sha256"]
    return report


def main():
    parser = argparse.ArgumentParser(__doc__)
    for k in ("parent", "dataset", "output", "config"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings = json.loads(args.config.read_text())
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    active = {}
    reports = {}
    write_json(
        args.output / "launch.json",
        {
            "pid": os.getpid(),
            "config_sha256": digest(args.config),
            "script_sha256": digest(__file__),
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "dataset_complete_sha256": digest(args.dataset / "complete.json"),
            "settings": settings,
        },
    )

    def status(stage, **kw):
        write_json(
            args.output / "status.json",
            {
                "stage": stage,
                "pid": os.getpid(),
                "seconds": time.perf_counter() - started,
                "active": {k: p.pid for k, (p, _) in active.items()},
                "completed": list(reports),
                **kw,
            },
        )

    try:
        for gpu, condition in enumerate(("uniform", "priority")):
            log = (args.output / f"{condition}.stdout").open("x")
            cmd = [
                sys.executable,
                "-m",
                "experiments.object_selection.hard_board_training",
                "--parent",
                str(args.parent),
                "--dataset",
                str(args.dataset),
                "--output",
                str(args.output / condition),
                "--config",
                str(args.config),
                "--condition",
                condition,
                "--device",
                f"cuda:{gpu}",
            ]
            active[condition] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log)
        while active:
            status("training")
            time.sleep(2)
            for condition, (p, log) in list(active.items()):
                if p.poll() is None:
                    continue
                log.close()
                if p.returncode != 0:
                    raise RuntimeError(f"{condition} exited{p.returncode}; outputs retained")
                reports[condition] = audit(args.output / condition, manifest, settings)
                del active[condition]
        a = json.loads((args.output / "uniform/initial-verification.json").read_text())
        b = json.loads((args.output / "priority/initial-verification.json").read_text())
        assert a == b
        assert (
            reports["uniform"]["target_sequence_sha256"]
            == reports["priority"]["target_sequence_sha256"]
        )
        write_json(
            args.output / "summary.json",
            {
                "reports": reports,
                "initialisation_and_target_sequence_match": True,
                "all_terminal_checks_passed": True,
                "seed": 0,
                "conditions": ["uniform", "priority"],
            },
        )
        status("ood_evaluation")
        with (args.output / "ood.stdout").open("x") as log:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/evaluate_selection_longer_ood.py",
                    "--dataset",
                    str(args.dataset),
                    "--runs",
                    str(args.output / "uniform"),
                    str(args.output / "priority"),
                    "--labels",
                    "uniform",
                    "priority",
                    "--output",
                    str(args.output / "ood"),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        status("complete")
    except BaseException as exc:
        for p, log in active.values():
            if p.poll() is None:
                p.terminate()
                p.wait()
            log.close()
        status("failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
