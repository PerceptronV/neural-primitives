"""Run joint-decoder grid cells or one declared config with retained learning curves."""

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.object_selection.data import digest
from experiments.object_selection.run import ROOT, sources, status
from language_regularisation.common.provenance import write_json

CELLS = (
    (4, 16),
    (4, 32),
    (8, 16),
    (8, 32),
    (16, 16),
    (16, 32),
    (32, 2),
    (32, 4),
    (32, 8),
    (32, 32),
)
DATASET = Path("runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset")


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single-config", type=Path)
    parser.add_argument("--gpu", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    root = args.output
    cells = CELLS
    configs = {
        cell: Path(
            f"configs/object_selection/slots{cell[0]}_alphabet{cell[1]}_grid_complete_v1.json"
        )
        for cell in cells
    }
    if args.single_config is not None:
        cfg = read(args.single_config)
        assert cfg["joint_updates"] == 24000 and cfg["snapshot_interval"] == 2000
        assert cfg["slots"] >= 2 and cfg["alphabet"] >= 2
        cells = ((cfg["slots"], cfg["alphabet"]),)
        configs = {cells[0]: args.single_config}
    for config in configs.values():
        assert config.is_file(), config
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    paths = [
        Path(__file__).resolve().relative_to(ROOT.resolve()),
        Path("scripts/run_selection_ood_curves.py"),
        *configs.values(),
    ]
    hashes = sources() | {str(p): digest(p) for p in paths}
    dataset_hash = digest(DATASET / "complete.json")
    for name in hashes:
        target = root / "sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    write_json(
        root / "request.json",
        {
            "sources": hashes,
            "dataset_complete_sha256": dataset_hash,
            "cells": cells,
            "ages": list(range(2000, 24001, 2000)),
            "authorisation": "User requested these joint-decoder configurations; retain4x2 exclusion",
            "scope": "Fresh seed0 cells;24000 updates;ID/OOD every2000;fixed final endpoint;no replacement decoders",
            "excluded": {"4x2": "User excluded insufficient capacity"},
        },
    )
    pending = queue.Queue()
    for cell in cells:
        pending.put(cell)
    lock = threading.Lock()
    reports = {}
    env = dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def verify():
        assert all(digest(ROOT / name) == sha for name, sha in hashes.items())
        assert digest(DATASET / "complete.json") == dataset_hash

    def run(label, arguments):
        verify()
        with (root / "logs" / f"{label}.log").open("x") as log:
            p = subprocess.Popen(
                [sys.executable, *arguments], stdout=log, stderr=subprocess.STDOUT, env=env
            )
            write_json(root / f"{label}-process.json", {"pid": p.pid, "args": arguments})
            code = p.wait()
        if code:
            raise RuntimeError(f"{label} exited{code}; failed outputs retained")
        verify()

    def worker(gpu):
        while True:
            try:
                cell = pending.get_nowait()
            except queue.Empty:
                return
            slots, alphabet = cell
            label = f"slots{slots}_alphabet{alphabet}"
            parent = root / label
            run(
                label,
                [
                    "-m",
                    "experiments.object_selection.estimator_comparison",
                    "--dataset",
                    str(DATASET),
                    "--output",
                    str(parent),
                    "--config",
                    str(configs[cell]),
                    "--condition",
                    "learned",
                    "--estimator",
                    "softmax",
                    "--seed",
                    "0",
                    "--device",
                    f"cuda:{gpu}",
                ],
            )
            run(
                label + "-curve",
                [
                    "scripts/run_selection_ood_curves.py",
                    "--evaluate-run",
                    str(parent),
                    "--output",
                    str(root / (label + "-curve")),
                    "--device",
                    f"cuda:{gpu}",
                ],
            )
            report = read(root / (label + "-curve") / "summary.json")
            assert report["fixed_endpoint"] == 24000 and not report["test_id_evaluated"]
            assert [row["updates"] for row in report["curve"]] == list(range(2000, 24001, 2000))
            with lock:
                reports[label] = report
                write_json(root / "completed-cells.json", reports)
                status(root, "training_and_curves", completed=list(reports), total=len(cells))

    try:
        status(root, "training_and_curves", completed=[], total=len(cells))
        devices = [args.gpu] if args.single_config is not None else [0, 1]
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futures = [pool.submit(worker, gpu) for gpu in devices]
            for future in futures:
                future.result()
        assert len(reports) == len(cells)
        verify()
        write_json(
            root / "summary.json",
            {
                "reports": reports,
                "fixed_endpoint": 24000,
                "test_id_evaluated": False,
                "excluded": ["4x2"],
            },
        )
        status(root, "complete", completed=list(reports), total=len(cells))
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
