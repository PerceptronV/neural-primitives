"""Run immutable analysis after fixed training and acquisition stages finish."""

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

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    out = a.output.resolve()
    source = out / "analysis-source"
    source.mkdir(exist_ok=False)
    scripts = source / "scripts"
    scripts.mkdir()
    files = [
        "meta_structure_audit.py",
        "meta_structure_frozen.py",
        "meta_structure_endpoint_edits.py",
    ]
    for name in files:
        shutil.copy2(ROOT / "scripts" / name, scripts / name)
    shutil.copy2(
        out / "source/scripts/run_shape_teachability.py", scripts / "run_shape_teachability.py"
    )
    shutil.copy2(__file__, source / "finish-controller.py")
    write_json(
        out / "analysis-binding.json",
        {
            "files": {str(p.relative_to(source)): digest(p) for p in source.rglob("*.py")},
            "scientific_binding": digest(out / "binding.json"),
        },
    )
    cfg = read(out / "config.json")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source) + ":" + str(out / "source") + ":" + str(out / "source/src")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    def run(cmd, name):
        with (out / f"{name}.log").open("w") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=out)
            write_json(
                out / "analysis-status.json",
                {"stage": name, "pid": os.getpid(), "worker_pid": proc.pid},
            )
            if proc.wait() != 0:
                raise RuntimeError(f"Failed {name}")

    def check_failure():
        if not (out / "status.json").exists():
            return  # The scheduler creates its first atomic status after launch.
        st = read(out / "status.json")
        if st.get("stage") == "failed":
            raise RuntimeError(f"Upstream failed: {st}")

    try:
        while not all(
            (out / "training" / f"{c}_{s}" / "status.json").exists()
            and read(out / "training" / f"{c}_{s}" / "status.json").get("stage") == "complete"
            for s in cfg["outer_seeds"]
            for c in cfg["conditions"]
        ):
            check_failure()
            write_json(
                out / "analysis-status.json", {"stage": "waiting_training", "pid": os.getpid()}
            )
            time.sleep(10)
        run(
            [
                sys.executable,
                str(scripts / "meta_structure_audit.py"),
                "--output",
                str(out),
                "--device",
                a.device,
            ],
            "audit",
        )
        while read(out / "status.json").get("stage") != "complete":
            check_failure()
            write_json(
                out / "analysis-status.json", {"stage": "waiting_acquisition", "pid": os.getpid()}
            )
            time.sleep(10)
        edits = out / "endpoint-edits"
        for mode in ("prepare", "execute", "report"):
            script = (
                scripts / "meta_structure_endpoint_edits.py"
                if mode == "prepare"
                else edits / "endpoint.py"
            )
            run(
                [
                    sys.executable,
                    str(script),
                    mode,
                    "--source",
                    str(out / "acquisition"),
                    "--output",
                    str(edits),
                    "--device",
                    a.device,
                ],
                f"edits-{mode}",
            )
        write_json(out / "analysis-status.json", {"stage": "complete", "pid": os.getpid()})
    except BaseException as e:
        write_json(
            out / "analysis-status.json",
            {
                "stage": "failed",
                "error": repr(e),
                "traceback": traceback.format_exc(),
                "pid": os.getpid(),
            },
        )
        raise


if __name__ == "__main__":
    main()
