"""Retain and evaluate every 2,000-update joint snapshot for16x8 and32x16."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.object_selection.continue_training import update_learning_rate
from experiments.object_selection.data import digest, load
from experiments.object_selection.run import ROOT, factory, producer, sources, status
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.analysis.interventions import remove_code
from language_regularisation.common.provenance import module_hash, write_json

DATASET = Path("runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset")
CELLS = ((32, 16), (16, 8))
REFERENCES = {
    "slots32_alphabet16": Path(
        "runs/object-selection-20261026-joint-slots32-alphabet16-v1/slots32_alphabet16"
    ),
    "slots16_alphabet8": Path(
        "runs/object-selection-20261026-joint-grid-missing-v1/slots16_alphabet8"
    ),
}


def read(path):
    return json.loads(Path(path).read_text())


def measure(p, c, records, output):
    """Read-only hard-channel classification; retain every target, prediction and loss."""
    if records.partition not in {"val_id", "test_ood"}:
        raise ValueError("Curve evaluation permits val_id and explicitly authorised test_ood only")
    arrays = {"target": [], "code_ids": []}
    for mode in ["identity", "no_code"]:
        arrays[mode + "_predicted"] = []
        arrays[mode + "_loss"] = []
    p.eval()
    c.eval()
    device = str(next(p.parameters()).device)
    with torch.inference_mode():
        for start in range(0, len(records), 128):
            batch = records.batch(slice(start, start + 128), device)
            code = p(batch["goal"]).validate(hard=True)
            arrays["target"].extend(batch["target"].cpu().tolist())
            arrays["code_ids"].extend(code.ids.cpu().tolist())
            for mode, z in [("identity", code), ("no_code", remove_code(code))]:
                scores = c(batch["candidates"], z)
                assert torch.isfinite(scores).all()
                losses = F.cross_entropy(scores, batch["target"], reduction="none")
                arrays[mode + "_predicted"].extend(scores.argmax(-1).cpu().tolist())
                arrays[mode + "_loss"].extend(losses.cpu().tolist())
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    assert np.array_equal(arrays["target"], np.array([r["target"] for r in records.rows]))
    report = {}
    for mode in ["identity", "no_code"]:
        correct = arrays[mode + "_predicted"] == arrays["target"]
        arrays[mode + "_correct"] = correct
        report[mode] = {
            "accuracy": float(correct.mean()),
            "correct": int(correct.sum()),
            "records": len(records),
            "cross_entropy": float(arrays[mode + "_loss"].mean()),
        }
    np.savez_compressed(output, **arrays)
    report["trials_sha256"] = digest(output)
    return report


def evaluate_curve(run, output, device):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    assert read(run / "status.json")["stage"] == "complete"
    cfg = read(run / "config.json")
    binding = read(run / "request.json")
    assert all(
        digest(ROOT / name) == digest(run / "sources" / name) == sha
        for name, sha in binding["sources"].items()
    )
    label = f"slots{cfg['slots']}_alphabet{cfg['alphabet']}"
    reference = REFERENCES.get(label)
    if reference is not None:
        assert read(run / "initial-verification.json") == read(
            reference / "initial-verification.json"
        )
    interval, total = cfg["snapshot_interval"], cfg["joint_updates"]
    assert interval > 0 and total > 0 and total % interval == 0
    expected_ages = list(range(interval, total + 1, interval))
    assert (
        sorted(int(p.stem.split("-")[-1]) for p in run.glob("recovery-step-*.pt")) == expected_ages
    )
    data = load(DATASET, final=True)
    for split in ["val_id", "test_ood"]:
        write_json(output / f"{split}-records.json", list(data[split].record_ids))
    p = producer("learned", cfg, 0, device)
    c = factory("learned", cfg)().to(device)
    rows = []
    started = time.perf_counter()
    for age in expected_ages:
        snapshot = run / f"recovery-step-{age}.pt"
        sha = digest(snapshot)
        saved = torch.load(snapshot, map_location="cpu", weights_only=False)
        assert saved["total_update"] == saved["additional_update"] == age
        assert saved["model_config"] == cfg and saved["binding"] == binding
        assert saved["binding"]["dataset_complete_sha256"] == digest(DATASET / "complete.json")
        assert {int(s["step"]) for s in saved["optimiser"]["state"].values()} == {age}
        assert (
            abs(saved["optimiser"]["param_groups"][0]["lr"] - update_learning_rate(cfg, age, total))
            < 1e-12
        )
        for name, model in [("producer", p), ("consumer", c)]:
            assert all(torch.isfinite(v).all() for v in saved[name].values())
            model.load_state_dict(saved[name])
        before = (module_hash(p), module_hash(c))
        result = {"updates": age, "snapshot_sha256": sha}
        for split in ["val_id", "test_ood"]:
            result[split] = measure(p, c, data[split], output / f"step-{age}-{split}-trials.npz")
        assert (module_hash(p), module_hash(c)) == before and digest(snapshot) == sha
        rows.append(result)
        write_json(output / "curve.json", rows)
        status(
            output,
            "evaluating",
            update=age,
            total=total,
            id_accuracy=result["val_id"]["identity"]["accuracy"],
            ood_accuracy=result["test_ood"]["identity"]["accuracy"],
        )
    final = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    original = (
        torch.load(reference / "checkpoint.pt", map_location="cpu", weights_only=False)
        if reference is not None
        else None
    )
    assert all(
        torch.equal(v, saved[name][k])
        for name in ["producer", "consumer"]
        for k, v in final[name].items()
    )
    same = (
        all(
            torch.equal(v, original[name][k])
            for name in ["producer", "consumer"]
            for k, v in final[name].items()
        )
        if original is not None
        else None
    )
    own_trials = np.load(run / "validation-trials.npz")
    final_trials = np.load(output / f"step-{total}-val_id-trials.npz")
    assert np.array_equal(own_trials["identity_predicted"], final_trials["identity_predicted"])
    report = {
        "curve": rows,
        "original_parameters_exactly_reproduced": same,
        "original_checkpoint_sha256": digest(reference / "checkpoint.pt")
        if reference is not None
        else None,
        "replay_checkpoint_sha256": digest(run / "checkpoint.pt"),
        "original_training": original["training"] if original is not None else None,
        "replay_training": final["training"],
        "initial_verification_equal": True if reference is not None else None,
        "fixed_endpoint": total,
        "test_id_evaluated": False,
        "evaluation_seconds": time.perf_counter() - started,
        "scope": "ID and OOD diagnostics at prespecified ages; no OOD updates or checkpoint selection",
    }
    write_json(output / "summary.json", report)
    status(output, "complete")


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--evaluate-run", type=Path)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.evaluate_run:
        evaluate_curve(args.evaluate_run, args.output, args.device)
        return
    torch.set_num_threads(1)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    configs = [
        Path(f"configs/object_selection/slots{s}_alphabet{a}_ood_curve_v1.json") for s, a in CELLS
    ]
    paths = configs + [Path(__file__).resolve().relative_to(ROOT.resolve())]
    hashes = sources() | {str(p): digest(p) for p in paths}
    dataset_hash = digest(DATASET / "complete.json")
    for name in hashes:
        dest = root / "sources" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    write_json(
        root / "request.json",
        {
            "sources": hashes,
            "dataset_complete_sha256": dataset_hash,
            "authorisation": "User requested OOD every2000 updates for32x16 and16x8 before the32-slot sweep",
            "ages": list(range(2000, 24001, 2000)),
            "cells": CELLS,
            "sweep_on_hold": True,
        },
    )
    env = dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def verify():
        assert all(digest(ROOT / n) == sha for n, sha in hashes.items())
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
            raise RuntimeError(f"{label} exited{code}; all outputs retained")
        verify()

    def worker(gpu, cell, config):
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
                str(config),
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
                str(Path(__file__).resolve()),
                "--evaluate-run",
                str(parent),
                "--output",
                str(root / (label + "-curve")),
                "--device",
                f"cuda:{gpu}",
            ],
        )

    try:
        status(root, "training_and_curves")
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(worker, gpu, cell, cfg)
                for gpu, (cell, cfg) in enumerate(zip(CELLS, configs))
            ]
            for f in futures:
                f.result()
        reports = {
            f"slots{s}_alphabet{a}": read(root / f"slots{s}_alphabet{a}-curve/summary.json")
            for s, a in CELLS
        }
        write_json(
            root / "summary.json",
            {
                "reports": reports,
                "test_id_evaluated": False,
                "fixed_endpoint": 24000,
                "sweep_on_hold": True,
            },
        )
        plot_rows = []
        plt = use_headless()
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for label, report in reports.items():
            pretty = label.replace("slots", "").replace("_alphabet", "×")
            for split, style in [("val_id", "--"), ("test_ood", "-")]:
                x = [r["updates"] for r in report["curve"]]
                y = [100 * r[split]["identity"]["accuracy"] for r in report["curve"]]
                loss = [r[split]["identity"]["cross_entropy"] for r in report["curve"]]
                for age, acc, ce in zip(x, y, loss):
                    plot_rows.append(
                        {
                            "model": pretty,
                            "split": split,
                            "updates": age,
                            "accuracy_percent": acc,
                            "cross_entropy": ce,
                        }
                    )
                axes[0].plot(x, y, style, marker="o", label=f"{pretty} {split}")
                axes[1].plot(x, loss, style, marker="o", label=f"{pretty} {split}")
        for ax in axes:
            ax.set_xlabel("Training updates")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Accuracy (%)")
        axes[1].set_ylabel("Cross-entropy")
        fig.tight_layout()
        save_figure(
            fig,
            root / "learning-curves.pdf",
            title="Fixed 2,000-update snapshots; ID/OOD diagnostics without selection",
            data=plot_rows,
            close=False,
        )
        fig.savefig(root / "learning-curves.png", dpi=160)
        plt.close(fig)
        verify()
        status(root, "complete")
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
