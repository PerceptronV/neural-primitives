"""Two GPU lanes: independent continuous encoders, replacement decoders and geometry."""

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

CONFIG = Path("configs/object_selection/continuous_d16_24k_seeds1_5_v1.json")
DATASET = Path("runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset")
DECODER_SEEDS = [2000, 2001]


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.output
    cfg = read(CONFIG)
    seeds = cfg["generator_seeds"]
    assert seeds == [1, 2, 3, 4, 5] and cfg["joint_updates"] == 24000
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    scripts = [
        Path(__file__).resolve().relative_to(ROOT.resolve()),
        Path("scripts/run_selection_stage2_continuous.py"),
        Path("scripts/run_selection_stage2.py"),
        Path("scripts/evaluate_selection_seed_ood.py"),
        Path("scripts/analyse_selection_continuous_geometry.py"),
        Path("scripts/analyse_selection_continuous_geometry_controls.py"),
        CONFIG,
        Path("configs/object_selection/stage2_continuous_d16_8192_v1.json"),
    ]
    hashes = sources() | {str(p): digest(p) for p in scripts}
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
            "encoder_seeds": seeds,
            "decoder_seeds": DECODER_SEEDS,
            "joint_updates": 24000,
            "decoder_updates": 8192,
            "geometry_decoder_seed": 2000,
            "scope": "Independent encoders; fixed endpoint; all outcomes retained; no OOD selection",
            "authorisation": "User goal: replicate best continuous system and inspect geometry across seeds",
        },
    )
    pending = queue.Queue()
    for seed in seeds:
        pending.put(seed)
    lock = threading.Lock()
    stop = threading.Event()
    completed = {}
    env = dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def verify():
        assert all(digest(ROOT / name) == sha for name, sha in hashes.items())
        assert digest(DATASET / "complete.json") == dataset_hash

    def run(label, arguments):
        if stop.is_set():
            raise RuntimeError("Another lane failed; no new command launched")
        verify()
        with (root / "logs" / f"{label}.log").open("x") as log:
            child = subprocess.Popen(
                [sys.executable, *map(str, arguments)],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
            write_json(
                root / f"{label}-process.json",
                {"pid": child.pid, "args": list(map(str, arguments))},
            )
            code = child.wait()
        if code:
            stop.set()
            raise RuntimeError(f"{label} exited {code}; outputs retained")
        verify()

    def worker(gpu):
        try:
            while not stop.is_set():
                try:
                    seed = pending.get_nowait()
                except queue.Empty:
                    return
                prefix = f"encoder-{seed}"
                base = root / prefix
                base.mkdir()
                parent = base / "joint"
                device = f"cuda:{gpu}"
                run(
                    prefix + "-joint",
                    [
                        "-m",
                        "experiments.object_selection.estimator_comparison",
                        "--dataset",
                        DATASET,
                        "--output",
                        parent,
                        "--config",
                        CONFIG,
                        "--condition",
                        "continuous",
                        "--estimator",
                        "softmax",
                        "--seed",
                        seed,
                        "--device",
                        device,
                    ],
                )
                assert read(parent / "status.json")["stage"] == "complete"
                acquisition = read("configs/object_selection/stage2_continuous_d16_8192_v1.json")
                acquisition.update(
                    experiment=f"continuous-encoder-{seed}-replacement-v1",
                    parent_run=str(parent),
                    parent_checkpoint_sha256=digest(parent / "checkpoint.pt"),
                    generator_seed=seed,
                    consumer_seeds=DECODER_SEEDS,
                )
                config_path = base / "acquisition-config.json"
                write_json(config_path, acquisition)
                for decoder_seed in DECODER_SEEDS:
                    run(
                        f"{prefix}-decoder-{decoder_seed}",
                        [
                            "scripts/run_selection_stage2_continuous.py",
                            "--config",
                            config_path,
                            "--output",
                            base / f"consumer-{decoder_seed}",
                            "--consumer-seed",
                            decoder_seed,
                            "--device",
                            device,
                        ],
                    )
                ood_cfg = base / "ood-config.json"
                write_json(
                    ood_cfg,
                    {
                        "dataset": str(DATASET),
                        "generator_seed": seed,
                        "consumer_seeds": DECODER_SEEDS,
                        "decoder_updates": 8192,
                        "conditions": {
                            "continuous": {
                                "producer_run": str(parent),
                                "decoder_template": str(
                                    base / "consumer-{seed}" / "decoder-step-8192.pt"
                                ),
                            }
                        },
                    },
                )
                run(
                    prefix + "-ood",
                    [
                        "scripts/evaluate_selection_seed_ood.py",
                        "--config",
                        ood_cfg,
                        "--output",
                        base / "ood",
                        "--device",
                        device,
                    ],
                )
                decoder = base / "consumer-2000/decoder-step-8192.pt"
                run(
                    prefix + "-geometry",
                    [
                        "scripts/analyse_selection_continuous_geometry.py",
                        "--parent",
                        parent,
                        "--decoder",
                        decoder,
                        "--output",
                        base / "geometry",
                        "--device",
                        device,
                        "--ood-trials",
                        base / "ood/continuous/2000/trials.npz",
                    ],
                )
                run(
                    prefix + "-controls",
                    [
                        "scripts/analyse_selection_continuous_geometry_controls.py",
                        "--parent",
                        parent,
                        "--decoder",
                        decoder,
                        "--analysis",
                        base / "geometry",
                        "--output",
                        base / "geometry-controls",
                        "--device",
                        device,
                    ],
                )
                for path in [
                    parent,
                    base / "consumer-2000",
                    base / "consumer-2001",
                    base / "ood",
                    base / "geometry",
                    base / "geometry-controls",
                ]:
                    assert read(path / "status.json")["stage"] == "complete"
                with lock:
                    completed[str(seed)] = {
                        "gpu": gpu,
                        "directory": str(base),
                        "ood": read(base / "ood/summary.json")["reports"]["continuous"],
                    }
                    write_json(root / "completed-encoders.json", completed)
                    status(root, "replicating", completed=list(completed), total=len(seeds))
        except BaseException:
            stop.set()
            raise

    try:
        status(root, "replicating", completed=[], total=len(seeds))
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(worker, gpu) for gpu in [0, 1]]
            for future in futures:
                future.result()
        assert set(map(int, completed)) == set(seeds)
        verify()
        write_json(
            root / "summary.json",
            {
                "encoders": completed,
                "test_id_evaluated": False,
                "selection": "All five fixed-budget encoder outcomes; no selection",
            },
        )
        status(root, "complete", completed=list(completed))
    except BaseException as exc:
        status(root, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
