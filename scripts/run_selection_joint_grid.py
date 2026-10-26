"""Run declared joint-decoder capacity cells at fixed training budgets."""

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest
from experiments.object_selection.run import ROOT, sources, status
from language_regularisation.common.provenance import write_json

CELLS = ((16, 8), (16, 4), (4, 8))
DATASET = Path("runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset")


def read(path):
    return json.loads(Path(path).read_text())


def config_path(slots, alphabet):
    return Path(
        f"configs/object_selection/balanced_discrete_slots{slots}_alphabet{alphabet}_24k_v1.json"
    )


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cells", nargs="+", help="Requested slots x alphabet, e.g.32x16")
    parser.add_argument("--devices", nargs="+", type=int, default=[0, 1])
    args = parser.parse_args()
    cells = tuple(tuple(map(int, cell.split("x"))) for cell in args.cells) if args.cells else CELLS
    if not cells or any(len(cell) != 2 or min(cell) < 2 for cell in cells):
        parser.error("Each cell requires slots>=2 and alphabet>=2")
    if len(set(cells)) != len(cells):
        parser.error("Duplicate cells are not permitted")
    if not args.devices or min(args.devices) < 0 or len(set(args.devices)) != len(args.devices):
        parser.error("GPU indices must be nonnegative and unique")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    extra = [
        Path(__file__).resolve().relative_to(ROOT.resolve()),
        Path("scripts/evaluate_selection_longer_ood.py"),
    ]
    extra += [config_path(*cell) for cell in cells]
    hashes = sources() | {str(p): digest(p) for p in extra}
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
            "devices": args.devices,
            "authorisation": "User requested these joint-decoder capacity cells",
            "scope": "Fresh seed0 per cell;24000 updates; fixed-final ID/OOD; no decoder replacement",
        },
    )
    env = dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def verify():
        assert all(digest(ROOT / name) == sha for name, sha in hashes.items())
        assert digest(DATASET / "complete.json") == dataset_hash

    def run(label, arguments):
        verify()
        with (root / "logs" / f"{label}.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, *arguments], stdout=log, stderr=subprocess.STDOUT, env=env
            )
            write_json(root / f"{label}-process.json", {"pid": process.pid, "args": arguments})
            code = process.wait()
        if code:
            raise RuntimeError(f"{label} exited{code}; outputs retained")
        verify()

    pending = queue.Queue()
    for cell in cells:
        pending.put(cell)

    def worker(gpu):
        while True:
            try:
                slots, alphabet = pending.get_nowait()
            except queue.Empty:
                return
            label = f"slots{slots}_alphabet{alphabet}"
            run(
                label,
                [
                    "-m",
                    "experiments.object_selection.estimator_comparison",
                    "--dataset",
                    str(DATASET),
                    "--output",
                    str(root / label),
                    "--config",
                    str(config_path(slots, alphabet)),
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
            assert read(root / label / "status.json")["stage"] == "complete"

    try:
        status(root, "joint_training", cells=cells)
        with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
            futures = [pool.submit(worker, gpu) for gpu in args.devices]
            for future in futures:
                future.result()
        labels = [f"slots{s}_alphabet{a}" for s, a in cells]
        status(root, "resident_ood")
        run(
            "resident-ood",
            [
                "scripts/evaluate_selection_longer_ood.py",
                "--dataset",
                str(DATASET),
                "--runs",
                *[str(root / label) for label in labels],
                "--labels",
                *labels,
                "--output",
                str(root / "resident-ood"),
            ],
        )
        manifest = read(DATASET / "manifest.json")
        ood = read(root / "resident-ood" / "summary.json")
        summaries = {}
        for (slots, alphabet), label in zip(cells, labels):
            parent = root / label
            ck = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)
            recovery = torch.load(parent / "recovery.pt", map_location="cpu", weights_only=False)
            assert ck["config"]["slots"] == slots and ck["config"]["alphabet"] == alphabet
            assert recovery["additional_update"] == recovery["total_update"] == 24000
            assert ck["training"]["selected_update"] == 24000
            steps = [int(v["step"]) for v in recovery["optimiser"]["state"].values()]
            assert steps and set(steps) == {24000}
            assert abs(recovery["optimiser"]["param_groups"][0]["lr"] - 1e-4) < 1e-12
            for module in ["producer", "consumer"]:
                assert ck[module].keys() == recovery[module].keys()
                assert all(
                    torch.equal(v, recovery[module][k]) and torch.isfinite(v).all()
                    for k, v in ck[module].items()
                )
            for split, path, ids in [
                ("val_id", parent / "validation-trials.npz", parent / "validation-records.json"),
                (
                    "test_ood",
                    root / "resident-ood" / label / "trials.npz",
                    root / "resident-ood" / label / "record-ids.json",
                ),
            ]:
                rows = manifest["splits"][split]
                target = np.array([r["target"] for r in rows])
                arr = np.load(path)
                assert read(ids) == [r["id"] for r in rows]
                assert np.array_equal(arr["target"], target)
                for mode in ["identity", "no_code"]:
                    assert np.array_equal(
                        arr[f"{mode}_correct"], arr[f"{mode}_predicted"] == target
                    )
                if split == "test_ood":
                    values = arr["channel_values"]
                    assert values.shape == (1024, slots, alphabet)
                    assert np.all((values == 0) | (values == 1)) and np.all(values.sum(-1) == 1)
            summaries[label] = {
                "slots": slots,
                "alphabet": alphabet,
                "training": read(parent / "training.json"),
                "ood": ood["reports"][label],
                "adam_states_verified": len(steps),
                "checkpoint_sha256": digest(parent / "checkpoint.pt"),
            }
        verify()
        write_json(
            root / "summary.json",
            {
                "cells": summaries,
                "source_corpus_unchanged": True,
                "complete_control_arrays": 4 * len(cells),
                "test_id_evaluated": False,
            },
        )
        status(root, "complete")
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
