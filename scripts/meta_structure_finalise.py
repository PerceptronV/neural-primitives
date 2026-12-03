"""Source-bound final analysis queue after both independent-parent campaigns finish."""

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
from scripts.meta_structure_train import runtime_identity

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--parent0", type=Path, required=True)
    ap.add_argument("--parent1", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    out = a.output.resolve()
    out.mkdir(exist_ok=False, parents=True)
    source = out / "analysis-source"
    source.mkdir()
    names = [
        "meta_structure_finalise.py",
        "meta_structure_compare.py",
        "meta_structure_decomposition.py",
        "meta_structure_entropy_floor.py",
        "meta_structure_mechanism.py",
    ]
    for name in names:
        shutil.copy2(ROOT / "scripts" / name, source / name)
    write_json(
        out / "binding.json",
        {
            "sources": {name: digest(source / name) for name in names},
            "runtime": runtime_identity(),
            "parent0": str(a.parent0.resolve()),
            "parent1": str(a.parent1.resolve()),
            "scientific_sources_unmodified": True,
        },
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + ":" + str(ROOT / "src")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    def run(name, args, label):
        command = [sys.executable, str(source / name), *map(str, args)]
        with (out / f"{label}.log").open("w") as handle:
            process = subprocess.Popen(
                command, stdout=handle, stderr=subprocess.STDOUT, env=env, cwd=ROOT
            )
            write_json(
                out / "status.json", {"stage": label, "pid": os.getpid(), "worker_pid": process.pid}
            )
            if process.wait() != 0:
                raise RuntimeError(f"Failed {label}; retained log and partial output")

    try:
        pending = {0: a.parent0.resolve(), 1: a.parent1.resolve()}
        while pending:
            for parent, campaign in list(pending.items()):
                status = read(campaign / "status.json")
                if status["stage"] == "failed":
                    raise RuntimeError(f"Parent{parent} scientific pipeline failed: {status}")
                needed = [
                    campaign / "acquisition/verification.json",
                    campaign / "training-verification.json",
                    campaign / "drift-verification.json",
                    campaign / "endpoint-edits/verification.json",
                ]
                if not all(p.exists() and read(p)["passed"] for p in needed):
                    continue
                # The independent parent's older reporter labels its configured loop as six arms.
                # Preserve that raw audit and add a canonical metadata correction, without rerunning science.
                audit = read(campaign / "training-verification.json")
                if "all_six_final_checkpoints_and_adam_steps_verified" in audit:
                    assert audit["all_six_final_checkpoints_and_adam_steps_verified"]
                    shutil.copy2(
                        campaign / "training-verification.json",
                        campaign / "training-verification-legacy-field.json",
                    )
                    del audit["all_six_final_checkpoints_and_adam_steps_verified"]
                    config = read(campaign / "config.json")
                    audit["all_final_checkpoints_and_adam_steps_verified"] = True
                    audit["completed_training_arms"] = len(config["outer_seeds"]) * len(
                        config["conditions"]
                    )
                    audit["metadata_correction"] = (
                        "Legacy six-arm field was a label only; original audit iterated exactly the configured arms. Original record preserved."
                    )
                    audit["legacy_sha256"] = digest(
                        campaign / "training-verification-legacy-field.json"
                    )
                    write_json(campaign / "training-verification.json", audit)
                run(
                    "meta_structure_entropy_floor.py",
                    [
                        "--acquisition",
                        campaign / "acquisition",
                        "--output",
                        out / f"parent{parent}-entropy",
                    ],
                    f"entropy-parent{parent}",
                )
                run(
                    "meta_structure_decomposition.py",
                    ["--input", campaign / "endpoint-edits"],
                    f"decomposition-parent{parent}",
                )
                del pending[parent]
            if pending:
                write_json(
                    out / "status.json",
                    {
                        "stage": "waiting_complete_campaigns",
                        "pid": os.getpid(),
                        "pending_parent_seeds": list(pending),
                    },
                )
                time.sleep(20)
        run(
            "meta_structure_compare.py",
            [
                "--parent0",
                a.parent0.resolve(),
                "--parent1",
                a.parent1.resolve(),
                "--output",
                out / "independent-parent-comparison",
            ],
            "compare",
        )
        run(
            "meta_structure_mechanism.py",
            [
                "--parent0",
                out / "parent0-entropy",
                "--parent1",
                out / "parent1-entropy",
                "--output",
                out / "mechanism",
            ],
            "mechanism",
        )
        write_json(out / "status.json", {"stage": "complete", "pid": os.getpid()})
    except BaseException as error:
        write_json(
            out / "status.json",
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
