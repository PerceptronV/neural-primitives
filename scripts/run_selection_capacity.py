"""Declared-capacity discrete experiment with fixed-budget decoder replacement."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest
from experiments.object_selection.run import ROOT, factory, producer, sources, status
from language_regularisation.common.provenance import module_hash, write_json


def read(p):
    return json.loads(Path(p).read_text())


def main():
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--joint-device", default="cuda:0")
    args = ap.parse_args()
    root = args.output
    dataset = Path("runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset")
    config = args.config.resolve().relative_to(ROOT.resolve())
    declared = read(config)
    slots, alphabet = declared["slots"], declared["alphabet"]
    assert slots >= 2 and alphabet >= 2
    label = f"slots{slots}_alphabet{alphabet}"
    root.mkdir(exist_ok=False)
    (root / "logs").mkdir()
    paths = [
        Path(__file__).resolve().relative_to(ROOT.resolve()),
        config,
        Path("scripts/run_selection_stage2_capacity.py"),
        Path("scripts/run_selection_stage2.py"),
        Path("scripts/evaluate_selection_seed_ood.py"),
        Path("scripts/evaluate_selection_longer_ood.py"),
        Path("scripts/analyse_selection_disentanglement.py"),
        Path("configs/object_selection/stage2_slots4_8192_v1.json"),
    ]
    hashes = sources() | {str(p): digest(p) for p in paths}
    for name in hashes:
        dest = root / "sources" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    write_json(
        root / "request.json",
        {
            "sources": hashes,
            "config": read(config),
            "dataset_complete_sha256": digest(dataset / "complete.json"),
            "authorisation": f"User requested {slots} slots with alphabet size {alphabet}; preserve prior experiments",
            "scope": "One fresh encoder seed0, resident ID/OOD, two fresh decoders2000/2001 at8192; no meta-learning or test-ID inference",
        },
    )
    env = dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    dataset_hash = digest(dataset / "complete.json")

    def verify():
        assert all(digest(ROOT / k) == v for k, v in hashes.items())
        assert digest(dataset / "complete.json") == dataset_hash

    def run(label, args):
        verify()
        with (root / "logs" / (label + ".log")).open("x") as f:
            process = subprocess.Popen(
                [sys.executable, *map(str, args)], stdout=f, stderr=subprocess.STDOUT, env=env
            )
            write_json(root / (label + "-process.json"), {"pid": process.pid, "args": args})
            code = process.wait()
        if code:
            raise RuntimeError(f"{label} exited {code}; retain all outputs")
        verify()

    parent = root / "learned-seed0"
    try:
        status(root, "joint_training")
        run(
            "joint",
            [
                "-m",
                "experiments.object_selection.estimator_comparison",
                "--dataset",
                str(dataset),
                "--output",
                str(parent),
                "--config",
                str(config),
                "--condition",
                "learned",
                "--estimator",
                "softmax",
                "--seed",
                "0",
                "--device",
                args.joint_device,
            ],
        )
        assert read(parent / "status.json")["stage"] == "complete"
        ck = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)
        assert (ck["config"]["slots"], ck["config"]["alphabet"]) == (slots, alphabet)
        assert ck["training"]["selected_update"] == declared["joint_updates"]
        for kind, make in [
            ("producer", lambda: producer("learned", ck["config"], 0, "cpu")),
            ("consumer", factory("learned", ck["config"])),
        ]:
            model = make()
            model.load_state_dict(ck[kind])
            assert module_hash(model) == ck[kind + "_hash"]
        status(root, "resident_ood")
        run(
            "resident-ood",
            [
                "scripts/evaluate_selection_longer_ood.py",
                "--dataset",
                str(dataset),
                "--runs",
                str(parent),
                "--labels",
                label,
                "--output",
                str(root / "resident-ood"),
            ],
        )
        cfg = read("configs/object_selection/stage2_slots4_8192_v1.json")
        cfg.update(
            experiment=f"object-selection-stage2-{label}-8192-v1",
            slots=slots,
            alphabet=alphabet,
            parent_run=str(parent),
            parent_checkpoint_sha256=digest(parent / "checkpoint.pt"),
            scope="Frozen declared-capacity producer; two replacement decoders; matched Stage2 recipe",
        )
        cfgpath = root / "stage2-config.json"
        write_json(cfgpath, cfg)
        stage2 = root / "stage2"
        status(root, "replacement_decoders")
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(
                    run,
                    f"decoder-{seed}",
                    [
                        "scripts/run_selection_stage2_capacity.py",
                        "--config",
                        str(cfgpath),
                        "--output",
                        str(stage2 / f"consumer-{seed}"),
                        "--consumer-seed",
                        str(seed),
                        "--device",
                        f"cuda:{gpu}",
                    ],
                )
                for gpu, seed in enumerate(cfg["consumer_seeds"])
            ]
            for future in futures:
                future.result()
        for age in [2048, 8192]:
            status(root, "replacement_ood", updates=age)
            ecfg = root / f"ood-{age}-config.json"
            write_json(
                ecfg,
                {
                    "dataset": str(dataset),
                    "consumer_seeds": cfg["consumer_seeds"],
                    "decoder_updates": age,
                    "conditions": {
                        label: {
                            "producer_run": str(parent),
                            "decoder_template": str(
                                stage2 / "consumer-{seed}" / f"decoder-step-{age}.pt"
                            ),
                        }
                    },
                },
            )
            run(
                f"replacement-ood-{age}",
                [
                    "scripts/evaluate_selection_seed_ood.py",
                    "--config",
                    str(ecfg),
                    "--output",
                    str(root / f"replacement-ood-{age}"),
                    "--device",
                    "cuda:0",
                ],
            )
        status(root, "disentanglement_analysis")
        run(
            "disentanglement",
            [
                "scripts/analyse_selection_disentanglement.py",
                "--run",
                str(parent),
                "--dataset",
                str(dataset),
                "--output",
                str(root / "disentanglement"),
                "--device",
                "cpu",
            ],
        )
        manifest = read(dataset / "manifest.json")
        target = np.array([x["target"] for x in manifest["splits"]["val_id"]])
        checked = 0
        for seed in cfg["consumer_seeds"]:
            out = stage2 / f"consumer-{seed}"
            a = read(out / "acquisition.json")
            assert (
                a["producer_unchanged"]
                and a["producer_gradients_absent"]
                and a["producer_hash"] == ck["producer_hash"]
            )
            assert a["costs"]["consumer_updates"] == 8192
            for row in a["curve"]:
                age = row["updates"]
                arr = np.load(out / f"step-{age}-trials.npz")
                assert np.array_equal(arr["target"], target) and np.array_equal(
                    arr["correct"], arr["predicted"] == target
                )
                assert abs(arr["correct"].mean() - row["exact_accuracy"]) < 1e-7
                assert digest(out / f"decoder-step-{age}.pt") == row["snapshot_sha256"]
                checked += 1
        write_json(
            root / "summary.json",
            {
                "resident": read(parent / "training.json"),
                "resident_ood": read(root / "resident-ood" / "summary.json"),
                "replacement_ood": {
                    str(age): read(root / f"replacement-ood-{age}" / "summary.json")
                    for age in [2048, 8192]
                },
                "verified_id_snapshots": checked,
                "producer_hash": ck["producer_hash"],
                "test_id_evaluated": False,
            },
        )
        verify()
        status(root, "complete")
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
