"""Durable diagnostic queue for complete model banks; never alters training jobs."""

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


def run(out):
    cfg = read(out / "request.json")
    roots = {k: Path(v) for k, v in cfg["roots"].items()}
    binding = read(out / "binding.json")
    for name, sha in binding["sources"].items():
        assert digest(out / "source" / name) == sha
    done = []

    def complete(path):
        return path.exists() and read(path).get("stage") == "complete"

    def module(name, *args):
        return [sys.executable, "-m", "experiments.visual_nli." + name, *map(str, args)]

    phases = [
        (
            "hard_standard",
            lambda: complete(roots["hard"] / "campaign-status.json"),
            [
                module(
                    "confirmation",
                    "assess",
                    "--run",
                    roots["hard"],
                    "--output",
                    roots["hard"] / "confirmation-bank",
                    "--device",
                    "cuda:0",
                ),
                module("analysis", "--output", roots["hard"], "--device", "cuda:0"),
                module("confirmation_report", "--output", roots["hard"]),
            ],
        ),
        *[
            (
                f"symbols_{key}",
                lambda key=key: (
                    (roots[key] / "mechanism-verification.json").exists()
                    and (roots[key] / "confirmation-audit.json").exists()
                ),
                [module("symbol_edits", "--output", roots[key], "--device", "cuda:0")],
            )
            for key in ("primary", "pooled", "hard")
        ],
        (
            "noise_all_twelve",
            lambda: all(
                (roots[k] / "confirmation-audit.json").exists() for k in ("primary", "pooled")
            ),
            [
                module(
                    "noise_actual",
                    "--primary",
                    roots["primary"],
                    "--pooled",
                    roots["pooled"],
                    "--output",
                    out / "noise-actual",
                    "--device",
                    "cuda:0",
                ),
                module(
                    "noise_bound",
                    "--primary",
                    roots["primary"],
                    "--pooled",
                    roots["pooled"],
                    "--output",
                    out / "noise-bound",
                ),
            ],
        ),
        (
            "adaptive_summary",
            lambda: all(
                (roots[k] / "confirmation-audit.json").exists()
                for k in ("primary", "pooled", "hard")
            ),
            [
                module(
                    "followup_report",
                    "--primary",
                    roots["primary"],
                    "--pooled",
                    roots["pooled"],
                    "--hard",
                    roots["hard"],
                    "--output",
                    out,
                ),
                module(
                    "ceilings",
                    "--roots",
                    roots["primary"],
                    roots["pooled"],
                    roots["hard"],
                    "--output",
                    out,
                ),
            ],
        ),
        (
            "fresh_ceiling",
            lambda: complete(roots["acquisition"] / "status.json"),
            [module("ceilings", "--acquisition", roots["acquisition"])],
        ),
    ]
    while len(done) < len(phases):
        for key, root in roots.items():
            path = root / ("status.json" if key == "acquisition" else "campaign-status.json")
            if path.exists() and read(path).get("stage") == "failed":
                raise RuntimeError(f"Dependency failed: {root}")
        for name, ready, commands in phases:
            if name in done or not ready():
                continue
            for i, command in enumerate(commands):
                write_json(
                    out / "status.json",
                    {
                        "stage": "running",
                        "phase": name,
                        "command": command,
                        "done": done,
                        "pid": os.getpid(),
                    },
                )
                with (out / f"{name}-{i}.log").open("w") as log:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            done.append(name)
            write_json(
                out / f"{name}-complete.json",
                {"complete": True, "time": time.time(), "commands": commands},
            )
        write_json(
            out / "status.json",
            {
                "stage": "waiting",
                "done": done,
                "pending": [name for name, _, _ in phases if name not in done],
                "pid": os.getpid(),
            },
        )
        if len(done) < len(phases):
            time.sleep(20)
    write_json(out / "status.json", {"stage": "complete", "done": done, "pid": os.getpid()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    try:
        run(a.output)
    except BaseException as e:
        write_json(
            a.output / "status.json", {"stage": "failed", "error": repr(e), "pid": os.getpid()}
        )
        raise


if __name__ == "__main__":
    main()
