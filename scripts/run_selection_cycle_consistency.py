"""Bound two-GPU queue for the predeclared matched cycle-loss comparison."""

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.object_selection.data import digest
from experiments.object_selection.run import ROOT, sources, status
from language_regularisation.common.provenance import write_json

DATASET = Path("runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset")
CONFIG = Path("configs/object_selection/cycle_consistency_24k.json")
MODES = ["expected", "correct", "baseline"]


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--warm-start", action="store_true")
    ap.add_argument("--devices", type=int, nargs="+", default=[0, 1])
    args = ap.parse_args()
    assert args.devices and len(set(args.devices)) == len(args.devices)
    assert set(args.devices) <= {0, 1}
    dataset = args.dataset
    config = args.config
    declared = json.loads(config.read_text())
    if (
        declared.get("dataset_complete_sha256") is not None
        and digest(dataset / "complete.json") != declared["dataset_complete_sha256"]
    ):
        raise ValueError("Dataset differs from the registered training recipe")
    assert bool(declared.get("predecessor_checkpoint")) == args.warm_start
    modes = declared.get("cycle_modes", MODES)
    assert modes and len(set(modes)) == len(modes) and set(modes) <= set(MODES)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    extra = [
        Path(__file__).resolve().relative_to(ROOT.resolve()),
        config,
        Path("scripts/report_selection_cycle_consistency.py"),
        Path("scripts/evaluate_selection_longer_ood.py"),
        Path("scripts/analyse_selection_disentanglement.py"),
    ]
    hashes = sources() | {str(p): digest(p) for p in extra}
    datahash = digest(dataset / "complete.json")
    for name in hashes:
        dest = root / "sources" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    write_json(
        root / "request.json",
        {
            "sources": hashes,
            "dataset_complete_sha256": datahash,
            "dataset": str(dataset.resolve()),
            "modes": modes,
            "config": declared,
            "devices": args.devices,
            "authorisation": "User authorised training with the explicitly declared cycle modes and endpoint evaluation",
            "selection": declared["selection"],
            "warm_start": args.warm_start,
            "seed": declared.get("seed", 0),
        },
    )
    env = dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def verify():
        assert all(digest(ROOT / k) == v for k, v in hashes.items())
        assert digest(dataset / "complete.json") == datahash

    def run(label, arguments):
        verify()
        with (root / "logs" / f"{label}.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, *arguments], stdout=log, stderr=subprocess.STDOUT, env=env
            )
            write_json(root / f"{label}-process.json", {"pid": process.pid, "args": arguments})
            code = process.wait()
        if code:
            raise RuntimeError(f"{label} exited {code}; retained")
        verify()

    pending = queue.Queue()
    for mode in modes:
        pending.put(mode)

    def worker(gpu):
        while True:
            try:
                mode = pending.get_nowait()
            except queue.Empty:
                return
            run(
                mode,
                [
                    "-m",
                    "experiments.object_selection.warm_cycle"
                    if args.warm_start
                    else "experiments.object_selection.cycle_experiment",
                    "--dataset",
                    str(dataset),
                    "--config",
                    str(config),
                    "--mode",
                    mode,
                    "--device",
                    f"cuda:{gpu}",
                    "--output",
                    str(root / mode),
                ],
            )

    started = time.perf_counter()
    try:
        status(root, "training", modes=modes)
        with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
            futures = [pool.submit(worker, gpu) for gpu in args.devices]
            for future in futures:
                future.result()
        status(root, "resident_ood")
        run(
            "resident-ood",
            [
                "scripts/evaluate_selection_longer_ood.py",
                "--dataset",
                str(dataset),
                "--runs",
                *[str(root / m) for m in modes],
                "--labels",
                *modes,
                "--output",
                str(root / "resident-ood"),
                *(["--device", f"cuda:{args.devices[0]}"] if len(args.devices) == 1 else []),
            ],
        )
        status(root, "code_analysis")
        for mode in modes:
            run(
                f"codes-{mode}",
                [
                    "scripts/analyse_selection_disentanglement.py",
                    "--run",
                    str(root / mode),
                    "--dataset",
                    str(dataset),
                    "--output",
                    str(root / "code-analysis" / mode),
                    "--device",
                    f"cuda:{args.devices[0]}",
                ],
            )
        status(root, "auditing")
        run(
            "report",
            [
                "scripts/report_selection_cycle_consistency.py",
                "--root",
                str(root),
                "--dataset",
                str(dataset),
                "--device",
                f"cuda:{args.devices[0]}",
            ],
        )
        verify()
        status(root, "complete", wall_seconds=time.perf_counter() - started)
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
