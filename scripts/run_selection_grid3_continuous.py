"""Fresh grid3 continuous control, complete ID/OOD assessment and state audit."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest
from experiments.object_selection.ontology import GRID3_SCHEMA
from experiments.object_selection.run import ROOT, factory, producer, sources, status
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.acquisition import fresh_consumer
from language_regularisation.training.core import BatchSchedule


def read(path):
    return json.loads(Path(path).read_text())


def validate_recipe(cfg):
    if (cfg["slots"], cfg["alphabet"], cfg["generator_seeds"], cfg["conditions"]) != (
        16,
        8,
        [0],
        ["continuous"],
    ):
        raise ValueError("This control requires fresh seed0 and 128 continuous outputs")
    if cfg.get("score_normalisation") is not None or cfg.get("score_scale") != 1:
        raise ValueError("Continuous control must be unrestricted")
    if cfg.get("objective") != "task cross entropy only" or any(
        k.startswith(("cycle_", "contrastive_"))
        or k in {"checkpoint", "resume_from", "predecessor_checkpoint", "predecessor_recovery"}
        for k in cfg
    ):
        raise ValueError("This task-only control cannot inherit state or use discrete auxiliaries")


def audit(root, cfg, manifest):
    parent = root / "continuous"
    checkpoint = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)
    recovery = torch.load(parent / "recovery.pt", map_location="cpu", weights_only=False)
    initial = read(parent / "initial-verification.json")
    p = producer("continuous", cfg, 0, "cpu")
    c = fresh_consumer(factory("continuous", cfg), seed_for("selection-resident", 0), "cpu")
    assert (initial["producer_hash"], initial["consumer_hash"]) == (module_hash(p), module_hash(c))
    reference = Path(cfg["discrete_reference"])
    discrete_initial = read(reference / "expected/initial-verification.json")
    assert all(
        initial[k] == discrete_initial[k] for k in ["producer_hash", "consumer_hash", "order_seed"]
    )
    assert checkpoint["condition"] == "continuous"
    steps = cfg["joint_updates"]
    assert recovery["total_update"] == recovery["additional_update"] == steps
    assert recovery["inherited_costs"] == {"updates": 0}
    assert all(int(v["step"]) == steps for v in recovery["optimiser"]["state"].values())
    assert checkpoint["training"]["selected_update"] == steps
    for part in ["producer", "consumer"]:
        assert all(
            torch.equal(t, recovery[part][k]) and torch.isfinite(t).all()
            for k, t in checkpoint[part].items()
        )
    state = recovery["schedule"]
    sampler = BatchSchedule(state["size"], state["batch_size"], seed_for("task-order", 0))
    for _ in range(steps):
        sampler.next()
    assert sampler.offset == state["offset"] and torch.equal(sampler.order, state["order"])
    assert torch.equal(sampler.rng.get_state(), state["rng"])
    trace = read(parent / "training-code-usage.json")
    assert [r["additional_update"] for r in trace] == list(
        range(0, steps + 1, cfg["diagnostic_interval"])
    )
    assert all(
        r["gradient_diagnostic"]["all_gradients_finite"] and r["usage"] is None for r in trace
    )
    scores = {}
    for split in ["val_id", "test_ood"]:
        where = parent if split == "val_id" else root / "resident-ood/continuous"
        trials = np.load(where / ("validation-trials.npz" if split == "val_id" else "trials.npz"))
        ids = read(where / ("validation-records.json" if split == "val_id" else "record-ids.json"))
        rows = manifest["splits"][split]
        assert ids == [r["id"] for r in rows]
        assert np.array_equal(trials["target"], [r["target"] for r in rows])
        scores[split] = {}
        for control in ["identity", "no_code"]:
            correct = trials[control + "_predicted"] == trials["target"]
            assert np.array_equal(correct, trials[control + "_correct"])
            scores[split][control] = {
                "correct": int(correct.sum()),
                "records": len(correct),
                "accuracy": float(correct.mean()),
            }
        if split == "test_ood":
            values = trials["channel_values"]
            assert values.shape == (len(rows), 16, 8) and np.isfinite(values).all()
            assert np.any((values != 0) & (values != 1))
    ood = read(root / "resident-ood/continuous/report.json")
    assert ood["channel"] == "continuous" and ood["code_usage"] is None
    assert digest(reference / "comparison/summary.json") == cfg["discrete_reference_sha256"]
    report = {
        "seed": 0,
        "condition": "continuous",
        "dimensions": 128,
        "updates": steps,
        "scores": scores,
        "ood_by_class": ood["by_class"],
        "discrete_ramped_reference": read(reference / "comparison/summary.json")["runs"][
            "expected"
        ]["splits"],
        "comparison": "Recipes differ in quantisation, normalisation and auxiliaries; one seed, not an isolated quantisation effect or seed uncertainty",
        "fresh_initial_hashes_verified": True,
        "same_initial_weights_as_discrete": True,
        "fresh_sampler_replayed": True,
        "inherited_updates": 0,
        "all_adam_ages": steps,
        "full_ordered_outcomes_verified": True,
        "channel_not_discretised": True,
        "test_id_evaluated": False,
        "checkpoint_sha256": digest(parent / "checkpoint.pt"),
        "costs": checkpoint["training"]["costs"],
    }
    write_json(root / "summary.json", report)
    write_json(
        root / "verification.json",
        {"passed": True, "summary_sha256": digest(root / "summary.json")},
    )
    return report


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument(
        "--config", type=Path, default=Path("configs/object_selection/grid3_continuous128_v1.json")
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = read(args.config)
    validate_recipe(cfg)
    dataset = Path(cfg["dataset"])
    manifest = read(dataset / "manifest.json")
    assert manifest["schema"] == GRID3_SCHEMA
    assert digest(dataset / "complete.json") == cfg["dataset_complete_sha256"]
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    extra = [
        Path(__file__).resolve().relative_to(ROOT.resolve()),
        args.config,
        Path("scripts/evaluate_selection_longer_ood.py"),
    ]
    binding = sources() | {str(p): digest(p) for p in extra}
    for name, sha in binding.items():
        dest = root / "sources" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
        assert digest(dest) == sha
    write_json(
        root / "request.json",
        {
            "config": cfg,
            "sources": binding,
            "pid": os.getpid(),
            "device": args.device,
            "authorisation": "Requested continuous version of grid3 selection",
        },
    )
    env = dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def verify():
        assert all(
            digest(ROOT / k) == digest(root / "sources" / k) == v for k, v in binding.items()
        )
        assert digest(dataset / "complete.json") == cfg["dataset_complete_sha256"]

    def run(phase, arguments):
        verify()
        with (root / "logs" / f"{phase}.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, *arguments], stdout=log, stderr=subprocess.STDOUT, env=env
            )
            status(root, phase, child_pid=process.pid, command=arguments)
            code = process.wait()
        if code:
            raise RuntimeError(f"{phase} exited {code}; partial outputs retained")
        verify()

    started = time.perf_counter()
    try:
        run(
            "training",
            [
                "-m",
                "experiments.object_selection.estimator_comparison",
                "--dataset",
                str(dataset),
                "--config",
                str(args.config),
                "--output",
                str(root / "continuous"),
                "--condition",
                "continuous",
                "--estimator",
                "softmax",
                "--seed",
                "0",
                "--device",
                args.device,
            ],
        )
        run(
            "resident_ood",
            [
                "scripts/evaluate_selection_longer_ood.py",
                "--dataset",
                str(dataset),
                "--runs",
                str(root / "continuous"),
                "--labels",
                "continuous",
                "--output",
                str(root / "resident-ood"),
                "--device",
                args.device,
            ],
        )
        status(root, "auditing")
        audit(root, cfg, manifest)
        verify()
        status(root, "complete", wall_seconds=time.perf_counter() - started)
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
