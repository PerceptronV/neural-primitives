"""Durable post-training evaluation queue; no training process or source is changed."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments.object_selection.data import digest
from experiments.visual_nli.run import read
from language_regularisation.common.provenance import write_json


def finish(primary, control, out, device):
    pending = [primary, control]
    done = []
    binding = read(out / "binding.json")
    for name, sha in binding["sources"].items():
        assert digest(out / "source" / name) == sha
    while pending:
        for root in list(pending):
            path = root / "campaign-status.json"
            state = read(path) if path.exists() else {}
            if state.get("stage") == "failed":
                raise RuntimeError(f"Training queue failed: {root}: {state}")
            if state.get("stage") != "complete":
                continue
            assert read(root / "verification.json")["passed"]
            commands = [
                [
                    sys.executable,
                    "-m",
                    "experiments.visual_nli.confirmation",
                    "assess",
                    "--run",
                    str(root),
                    "--output",
                    str(root / "confirmation-bank"),
                    "--device",
                    device,
                ],
                [
                    sys.executable,
                    "-m",
                    "experiments.visual_nli.analysis",
                    "--output",
                    str(root),
                    "--device",
                    device,
                ],
                [
                    sys.executable,
                    "-m",
                    "experiments.visual_nli.confirmation_report",
                    "--output",
                    str(root),
                ],
            ]
            for i, command in enumerate(commands):
                write_json(
                    out / "status.json",
                    {
                        "stage": "evaluating",
                        "pid": os.getpid(),
                        "root": str(root),
                        "command": command,
                        "done": done,
                    },
                )
                with (out / f"{root.name}-{i}.log").open("w") as log:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            done.append(str(root))
            pending.remove(root)
        if pending:
            write_json(
                out / "status.json",
                {
                    "stage": "waiting",
                    "pid": os.getpid(),
                    "pending": list(map(str, pending)),
                    "done": done,
                },
            )
            time.sleep(20)
    command = [
        sys.executable,
        "-m",
        "experiments.visual_nli.joint_report",
        "--primary",
        str(primary),
        "--control",
        str(control),
        "--output",
        str(out),
        "--device",
        device,
    ]
    with (out / "joint-report.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    write_json(
        out / "status.json", {"stage": "complete", "pid": os.getpid(), "models": 12, "roots": done}
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    try:
        finish(a.primary, a.control, a.output, a.device)
    except BaseException as e:
        write_json(
            a.output / "status.json", {"stage": "failed", "error": repr(e), "pid": os.getpid()}
        )
        raise


if __name__ == "__main__":
    main()
