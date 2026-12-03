"""Deadline-gated adaptive zero-noise campaign after the primary acquisitions."""

from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from experiments.visual_nli.run import read, verify_binding
from language_regularisation.common.provenance import write_json


def run(out, acquisition, control, deadline):
    cfg, _ = verify_binding(out)
    post = out / "postprocessing-source"
    binding = read(out / "postprocessing-binding.json")
    for name, sha in binding["sources"].items():
        assert digest(post / name) == sha

    def status(stage, **extra):
        write_json(
            out / "gate-status.json",
            {"pid": os.getpid(), "stage": stage, "time": time.time(), **extra},
        )

    def command(module, args, logname, training=False):
        source = out / "source" if training else post
        env = dict(os.environ)
        env["PYTHONPATH"] = str(source) + ":" + str(source / "src")
        log = (out / logname).open("w")
        p = subprocess.Popen(
            [sys.executable, "-m", "experiments.visual_nli." + module, *map(str, args)],
            cwd=source,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        return p, log

    def wait_all(jobs):
        errors = []
        for name, (p, log) in jobs.items():
            code = p.wait()
            log.close()
            if code:
                errors.append((name, code))
        if errors:
            raise RuntimeError(errors)

    try:
        while True:
            primary = read(acquisition / "status.json")
            if primary["stage"] == "failed":
                raise RuntimeError("Primary acquisition failed")
            if primary["stage"] == "complete":
                break
            status("waiting_for_all36_primary_consumers")
            time.sleep(20)
        if time.time() + 10 * 60 >= deadline:
            status("not_launched_deadline_gate", reason="Insufficient time even before preflight")
            return
        jobs = {
            m: command(
                "run",
                [
                    "worker",
                    "--output",
                    out,
                    "--mode",
                    m,
                    "--seed",
                    0,
                    "--device",
                    "cuda:0",
                    "--preflight",
                ],
                f"preflight-{m}.log",
                True,
            )
            for m in cfg["modes"]
        }
        status("paired_preflight", active={m: p.pid for m, (p, _) in jobs.items()})
        wait_all(jobs)
        preflight = []
        for mode in cfg["modes"]:
            dest = out / "preflight" / f"{mode}-seed0"
            s = read(dest / "summary.json")
            old = read(control / "models" / f"{mode}-seed0" / "summary.json")
            assert s["updates"] == 512
            for key in ["initial_hashes", "noise_first64_sha256", "parameters"]:
                assert s[key] == old[key], key
            rows = read(dest / "training.json")
            slopes = [
                (b["elapsed_seconds"] - a["elapsed_seconds"]) / (b["updates"] - a["updates"])
                for a, b in itertools.pairwise(rows)
                if b["updates"] - a["updates"] >= 50
            ]
            preflight.append(
                {
                    "mode": mode,
                    "median_seconds_per_update": float(np.median(slopes)),
                    "elapsed_seconds": s["elapsed_seconds"],
                    "peak_cuda_mib": s["peak_cuda_mib"],
                    "initialisation_first64_noise_match": True,
                }
            )
        slope = max(p["median_seconds_per_update"] for p in preflight)
        projected_seconds = 3 * (1.25 * cfg["updates"] * slope + 60) + 8 * 60
        projection = {
            "preflight": preflight,
            "workers": 2,
            "waves": 3,
            "conservative_seconds": projected_seconds,
            "finish_unix": time.time() + projected_seconds,
            "deadline_unix": deadline,
            "assumption": "Three concurrent shared/pooled waves; measured slower median update time ×1.25, plus60seconds/wave and8minutes audits; no budget shortening",
        }
        write_json(out / "deadline-preflight.json", projection)
        if projection["finish_unix"] > deadline:
            status("not_launched_deadline_gate", **projection)
            return
        status("ready_to_launch_after_eta_notification", **projection)
        while not (out / "launch-notified.json").exists():
            if time.time() + projected_seconds > deadline:
                status(
                    "not_launched_deadline_gate",
                    reason="ETA notification missed the fixed deadline gate",
                    **projection,
                )
                return
            time.sleep(5)
        status("full_campaign_started", **projection)
        for seed in cfg["seeds"]:
            jobs = {
                mode: command(
                    "run",
                    [
                        "worker",
                        "--output",
                        out,
                        "--mode",
                        mode,
                        "--seed",
                        seed,
                        "--device",
                        "cuda:0",
                    ],
                    f"{mode}-seed{seed}.log",
                    True,
                )
                for mode in cfg["modes"]
            }
            write_json(
                out / "campaign-status.json",
                {
                    "stage": "running",
                    "seed": seed,
                    "active": {m: p.pid for m, (p, _) in jobs.items()},
                    "pid": os.getpid(),
                },
            )
            wait_all(jobs)
        commands = [
            ("report", ["--output", out]),
            (
                "confirmation",
                [
                    "assess",
                    "--run",
                    out,
                    "--output",
                    out / "confirmation-bank",
                    "--device",
                    "cuda:0",
                ],
            ),
            ("analysis", ["--output", out, "--device", "cuda:0"]),
            ("confirmation_report", ["--output", out]),
            ("noise_training_report", ["--control", control, "--output", out]),
        ]
        for module, args in commands:
            status("postprocessing", module=module)
            wait_all({module: command(module, args, module + "-postprocessing.log")})
        write_json(
            out / "campaign-status.json", {"stage": "complete", "pid": os.getpid(), "models": 6}
        )
        status("complete", models=6)
    except BaseException as exc:
        status("failed", error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--acquisition", type=Path, required=True)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--deadline", type=float, required=True)
    a = p.parse_args()
    run(a.output, a.acquisition, a.control, a.deadline)
