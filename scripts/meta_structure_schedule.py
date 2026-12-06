"""Bounded two-worker scheduler; can adopt a verified live frozen-source training worker."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    q = Path(p).with_suffix(".tmp")
    q.write_text(json.dumps(d, indent=2) + "\n")
    q.replace(p)


def alive(pid):
    p = Path(f"/proc/{pid}/stat")
    return p.exists() and p.read_text().split(") ", 1)[1].split()[0] != "Z"


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    out = a.output.resolve()
    path = out / "source/scripts/meta_structure_train.py"
    spec = importlib.util.spec_from_file_location("bound_meta_structure_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.runtime()
    cfg, _binding = module.verify(out)
    jobs = [(c, s) for s in cfg["outer_seeds"] for c in cfg["conditions"]]
    active = {}
    handles = {}
    started = time.time()
    try:
        for c, s in jobs:
            d = out / "training" / f"{c}_{s}"
            if d.exists():
                state = read(d / "status.json")
                if state["stage"] == "complete":
                    continue
                pid = state["pid"]
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
                if (
                    state["stage"] != "training"
                    or not alive(pid)
                    or str(path) not in cmd
                    or " train " not in cmd
                ):
                    raise RuntimeError(f"Cannot adopt {d}: {state}")
                active[(c, s)] = pid
        while True:
            for key, pid in list(active.items()):
                c, s = key
                d = out / "training" / f"{c}_{s}"
                if not (d / "status.json").exists():
                    if not alive(pid):
                        raise RuntimeError(f"Worker stopped before status: {key}, PID {pid}")
                    continue
                state = read(d / "status.json")
                if state["stage"] == "complete":
                    if key in handles:
                        proc, stream = handles.pop(key)
                        assert proc.wait() == 0
                        stream.close()
                    del active[key]
                elif state["stage"] == "failed" or not alive(pid):
                    raise RuntimeError(f"Training failed/stopped {key}: {state}")
            pending = [
                (c, s)
                for c, s in jobs
                if (c, s) not in active and not (out / "training" / f"{c}_{s}").exists()
            ]
            while pending and len(active) < 2:
                c, s = pending.pop(0)
                key = (c, s)
                stream = (out / f"train-{c}-{s}-scheduler2.log").open("w")
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(path),
                        "train",
                        "--output",
                        str(out),
                        "--condition",
                        c,
                        "--seed",
                        str(s),
                        "--device",
                        a.device,
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                active[key] = proc.pid
                handles[key] = (proc, stream)
                # Creation is asynchronous; retain the in-memory pending/active exclusion.
            write(
                out / "status.json",
                {
                    "stage": "parallel_training",
                    "pid": os.getpid(),
                    "active": {f"{c}_{s}": p for (c, s), p in active.items()},
                    "elapsed_seconds": time.time() - started,
                },
            )
            if not active and not pending:
                break
            time.sleep(10)
        module.assessment(out, a.device)
        write(
            out / "status.json",
            {"stage": "complete", "pid": os.getpid(), "elapsed_seconds": time.time() - started},
        )
    except BaseException as exc:
        write(
            out / "status.json",
            {
                "stage": "failed",
                "pid": os.getpid(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
