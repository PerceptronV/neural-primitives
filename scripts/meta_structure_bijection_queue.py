"""Bounded single-worker queue for the preregistered six information-preserving controls."""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from language_regularisation.common.provenance import write_json
from scripts.run_shape_teachability import check_binding


def read(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--after-controls", type=Path)
    a = ap.parse_args()
    out = a.output.resolve()
    check_binding(out)
    cfg = read(out / "config.json")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(out / "source") + ":" + str(out / "source/src")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    try:
        if a.after_controls is not None:
            prior = a.after_controls.resolve()
            prior_cfg = read(prior / "config.json")
            while not all(
                (prior / "learners" / f"{label}-{seed}" / "status.json").exists()
                and read(prior / "learners" / f"{label}-{seed}" / "status.json")["stage"]
                == "complete"
                for label in prior_cfg["conditions"]
                for seed in prior_cfg["consumer_seeds"]
            ):
                if read(prior / "status.json")["stage"] == "failed":
                    raise RuntimeError(
                        "Previous control queue failed; independent replication held"
                    )
                write_json(
                    out / "status.json",
                    {
                        "stage": "waiting_previous_six_controls",
                        "pid": os.getpid(),
                        "previous": str(prior),
                    },
                )
                time.sleep(10)
        for seed in cfg["consumer_seeds"]:
            for label in cfg["conditions"]:
                cmd = [
                    sys.executable,
                    str(out / "source/scripts/run_shape_teachability.py"),
                    "worker",
                    "--output",
                    str(out),
                    "--condition",
                    label,
                    "--seed",
                    str(seed),
                    "--device",
                    a.device,
                ]
                with (out / f"{label}-{seed}.log").open("w") as f:
                    worker = subprocess.Popen(
                        cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=out
                    )
                    write_json(
                        out / "status.json",
                        {
                            "stage": "acquisition",
                            "pid": os.getpid(),
                            "worker_pid": worker.pid,
                            "condition": label,
                            "seed": seed,
                            "runtime_prefix": sys.prefix,
                        },
                    )
                    if worker.wait() != 0:
                        raise RuntimeError(f"Failed {label}/{seed}; retained all outcomes")
        source = Path(cfg["unscrambled_source"])
        while not all(
            (source / "learners" / f"{v['base_condition']}-{seed}" / "status.json").exists()
            and read(source / "learners" / f"{v['base_condition']}-{seed}" / "status.json")["stage"]
            == "complete"
            for v in cfg["conditions"].values()
            for seed in cfg["consumer_seeds"]
        ):
            write_json(
                out / "status.json",
                {"stage": "controls_complete_waiting_paired_baselines", "pid": os.getpid()},
            )
            time.sleep(10)
        cmd = [
            sys.executable,
            str(out / "source/scripts/meta_structure_bijection.py"),
            "report",
            "--output",
            str(out),
        ]
        with (out / "report.log").open("w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=out, check=True)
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
