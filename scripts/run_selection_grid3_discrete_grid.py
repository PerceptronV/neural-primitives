"""Bounded discrete grid with live OOD validation of immutable training snapshots."""

import argparse
import copy
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.continue_training import update_learning_rate
from experiments.object_selection.cycle_experiment import fresh_models
from experiments.object_selection.data import digest, load
from experiments.object_selection.run import ROOT, checkpoint, sources, status
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.core import BatchSchedule
from scripts.run_selection_ood_curves import measure


def read(path):
    return json.loads(Path(path).read_text())


def validate_spec(spec, recipe):
    expected = {(s, a) for s in [4, 8, 16, 32] for a in [2, 4, 8, 16, 32]} - {(4, 2)}
    expected |= {(3, 4), (32, 64)}
    cells = [(c["slots"], c["alphabet"]) for c in spec["cells"]]
    if len(cells) != 21 or set(cells) != expected or spec["seeds"] != [0, 1, 2]:
        raise ValueError("Require the declared 21 discrete architectures and seeds 0/1/2")
    if spec["devices"] != [0, 1]:
        raise ValueError("Use exactly one bounded training job on each GPU 0/1")
    required = {
        "joint_updates": 5000,
        "cycle_ramp_updates": 5000,
        "save_interval": 100,
        "snapshot_interval": 100,
        "cycle_schedule": "contrastive_linear_ramp",
        "cycle_weight": 0.1,
        "cycle_initial_fraction": 0.01,
        "cycle_gradient_clip_ratio": 0.5,
        "cycle_objective": "contrastive",
        "inherited_updates": 0,
        "contrastive_temperature": 0.1,
        "condition": "learned",
    }
    if any(recipe.get(k) != v for k, v in required.items()):
        raise ValueError("Recipe differs from the requested 5,000-update ramped discrete method")
    if recipe["lr_schedule"] != {
        "name": "warmup_cosine",
        "warmup_updates": 600,
        "final_ratio": 0.1,
    }:
        raise ValueError("Preserve the 600-update warmup and cosine final ratio")
    forbidden = {
        "parent",
        "reuse",
        "resume_from",
        "checkpoint",
        "predecessor_checkpoint",
        "predecessor_recovery",
    }
    if forbidden.intersection(recipe):
        raise ValueError("Fresh training only")
    for cell in spec["cells"]:
        if (
            forbidden.intersection(cell)
            or cell["label"] != f"slots{cell['slots']}_alphabet{cell['alphabet']}"
        ):
            raise ValueError("Invalid cell or inherited model")


def job_config(recipe, cell, seed, smoke=False):
    cfg = copy.deepcopy(recipe)
    cfg.update(
        slots=cell["slots"],
        alphabet=cell["alphabet"],
        seed=seed,
        generator_seeds=[seed],
        condition_label=cell["label"],
        experiment=f"grid3-discrete-{cell['label']}-seed{seed}",
    )
    if smoke:
        cfg.update(
            joint_updates=8,
            cycle_ramp_updates=8,
            save_interval=4,
            snapshot_interval=4,
            diagnostic_interval=4,
            diagnostic_records=16,
        )
        cfg["lr_schedule"]["warmup_updates"] = 2
    return cfg


def better_ood(current, best):
    """Exact accuracy comparison on the same full record set; earliest wins ties."""
    if best is not None and current["records"] != best["records"]:
        raise ValueError("Best selection requires the same complete validation set")
    return best is None or current["correct"] > best["correct"]


def bind_sources(root, extra):
    hashes = sources() | {str(p): digest(p) for p in extra}
    for name, sha in hashes.items():
        dest = root / "sources" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
        assert digest(dest) == sha
    return hashes


def verify_sources(root, hashes):
    assert all(digest(ROOT / n) == digest(root / "sources" / n) == h for n, h in hashes.items())


class OODTracker:
    def __init__(self, root, cfg, binding, data):
        self.root, self.cfg, self.binding, self.data = root, cfg, binding, data
        self.curve, self.best = [], None
        (root / "tracking").mkdir()
        for split in ["val_id", "test_ood"]:
            write_json(root / "tracking" / f"{split}-records.json", list(data[split].record_ids))

    def observe(self, age, p, c, snapshot_sha256):
        if self.curve and age <= self.curve[-1]["updates"]:
            raise ValueError("Tracking ages must increase strictly")
        before = module_hash(p), module_hash(c)
        modes = [(m, m.training) for model in [p, c] for m in model.modules()]
        row = {
            "updates": age,
            "snapshot_sha256": snapshot_sha256,
            "producer_hash": before[0],
            "consumer_hash": before[1],
        }
        try:
            for split in ["val_id", "test_ood"]:
                row[split] = measure(
                    p, c, self.data[split], self.root / "tracking" / f"step-{age}-{split}.npz"
                )
        finally:
            for m, mode in modes:
                m.training = mode
        assert before == (module_hash(p), module_hash(c))
        assert all(t.grad is None for model in [p, c] for t in model.parameters())
        report = {
            "selected_update": age,
            "selection": "Latest evaluated update",
            "ood_validation": row["test_ood"],
            "id_validation": row["val_id"],
            "validation_partition": "test_ood used explicitly as OOD development validation",
            "ood_selected_result_is_not_unbiased_test": True,
        }
        checkpoint(self.root / "latest.pt", p, c, self.cfg, "learned", report, self.binding)
        row["latest_checkpoint_sha256"] = digest(self.root / "latest.pt")
        if better_ood(
            row["test_ood"]["identity"],
            None if self.best is None else self.best["test_ood"]["identity"],
        ):
            report = dict(
                report,
                selection="Highest complete OOD validation accuracy; earliest update breaks ties",
            )
            checkpoint(
                self.root / "best-ood-accuracy.pt", p, c, self.cfg, "learned", report, self.binding
            )
            self.best = copy.deepcopy(row)
            self.best["best_checkpoint_sha256"] = digest(self.root / "best-ood-accuracy.pt")
        self.curve.append(row)
        write_json(self.root / "tracking/curve.json", self.curve)
        write_json(
            self.root / "tracking/summary.json",
            {
                "curve": self.curve,
                "best": self.best,
                "latest": row,
                "selection": "OOD validation accuracy; earliest tie",
                "test_id_evaluated": False,
                "seed": self.cfg["seed"],
                "slots": self.cfg["slots"],
                "alphabet": self.cfg["alphabet"],
            },
        )
        status(
            self.root,
            "tracking",
            update=age,
            requested=self.cfg["joint_updates"],
            ood_correct=row["test_ood"]["identity"]["correct"],
            best_ood_correct=self.best["test_ood"]["identity"]["correct"],
            best_update=self.best["updates"],
        )


def wait_for(path, child):
    while not path.exists():
        if child.poll() is not None:
            raise RuntimeError(
                f"Trainer exited {child.returncode} before {path}; partial output retained"
            )
        time.sleep(0.5)


def audit_training(run, cfg):
    rec = torch.load(run / "recovery.pt", map_location="cpu", weights_only=False)
    assert rec["total_update"] == rec["additional_update"] == cfg["joint_updates"]
    assert rec["inherited_costs"] == {"updates": 0}
    assert {int(v["step"]) for v in rec["optimiser"]["state"].values()} == {cfg["joint_updates"]}
    history = read(run / "cycle-batch-history.json")
    assert len(history) == cfg["joint_updates"]
    for age, row in enumerate(history, 1):
        weight = cfg["cycle_weight"] * (
            cfg["cycle_initial_fraction"]
            + (1 - cfg["cycle_initial_fraction"]) * (age - 1) / (cfg["cycle_ramp_updates"] - 1)
        )
        assert row["additional_update"] == age
        assert math.isclose(row["cycle_weight"], weight, rel_tol=1e-12)
        assert row["contrastive_weight"] == row["cycle_weight"]
        for g in row["cycle_gradient_clipping"].values():
            assert all(math.isfinite(v) for v in g.values())
            limit = cfg["cycle_gradient_clip_ratio"] * g["task_gradient_l2"]
            assert math.isclose(g["cycle_gradient_limit_l2"], limit, rel_tol=1e-12)
            assert g["weighted_cycle_gradient_l2_after_clip"] <= limit + 1e-12
    return rec


def finish_worker(root, cfg, tracker, p, c):
    run = root / "training"
    assert read(run / "status.json")["stage"] == "complete"
    rec = audit_training(run, cfg)
    saved = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    latest = torch.load(root / "latest.pt", map_location="cpu", weights_only=False)
    for part in ["producer", "consumer"]:
        assert all(
            torch.equal(v, rec[part][k]) and torch.equal(v, latest[part][k])
            for k, v in saved[part].items()
        )
    expected = list(range(0, cfg["joint_updates"] + 1, cfg["snapshot_interval"]))
    assert [r["updates"] for r in tracker.curve] == expected
    first_best = max(tracker.curve, key=lambda r: r["test_ood"]["identity"]["correct"])
    assert tracker.best["updates"] == first_best["updates"]
    best = torch.load(root / "best-ood-accuracy.pt", map_location="cpu", weights_only=False)
    assert best["training"]["selected_update"] == first_best["updates"]
    assert digest(root / "best-ood-accuracy.pt") == tracker.best["best_checkpoint_sha256"]
    for part, model in [("producer", p), ("consumer", c)]:
        model.load_state_dict(best[part])
        assert module_hash(model) == first_best[part + "_hash"]
    for split in ["val_id", "test_ood"]:
        check = measure(p, c, tracker.data[split], root / "tracking" / f"best-recheck-{split}.npz")
        assert check == first_best[split]
        for row in tracker.curve:
            arr = np.load(root / "tracking" / f"step-{row['updates']}-{split}.npz")
            assert np.array_equal(arr["target"], [r["target"] for r in tracker.data[split].rows])
            for mode in ["identity", "no_code"]:
                assert np.array_equal(
                    arr[mode + "_correct"], arr[mode + "_predicted"] == arr["target"]
                )
                assert int(arr[mode + "_correct"].sum()) == row[split][mode]["correct"]
                assert float(arr[mode + "_loss"].mean()) == row[split][mode]["cross_entropy"]
    own = np.load(run / "validation-trials.npz")
    tracked = np.load(root / "tracking" / f"step-{cfg['joint_updates']}-val_id.npz")
    assert np.array_equal(own["identity_predicted"], tracked["identity_predicted"])
    rows = [
        {
            "updates": r["updates"],
            "ood_accuracy": r["test_ood"]["identity"]["accuracy"],
            "ood_cross_entropy": r["test_ood"]["identity"]["cross_entropy"],
            "id_accuracy": r["val_id"]["identity"]["accuracy"],
        }
        for r in tracker.curve
    ]
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    axes[0].plot([r["updates"] for r in rows], [r["ood_cross_entropy"] for r in rows])
    axes[0].set_ylabel("OOD task cross-entropy (nats)")
    axes[1].plot(
        [r["updates"] for r in rows],
        [100 * r["ood_accuracy"] for r in rows],
        label="OOD validation",
    )
    axes[1].plot(
        [r["updates"] for r in rows],
        [100 * r["id_accuracy"] for r in rows],
        label="ID validation",
        alpha=0.6,
    )
    axes[1].scatter(
        [first_best["updates"]],
        [100 * first_best["test_ood"]["identity"]["accuracy"]],
        marker="*",
        s=100,
    )
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel("Optimiser update")
    save_figure(
        fig,
        root / "tracking/curve.pdf",
        title=f"Discrete {cfg['slots']}×{cfg['alphabet']}, seed {cfg['seed']}",
        data=rows,
    )
    fig.savefig(root / "tracking/curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    write_json(
        root / "verification.json",
        {
            "passed": True,
            "all_requested_ages": True,
            "all_losses_verified": True,
            "all_snapshot_sampler_states_verified": True,
            "initial_hashes_verified": True,
            "all_ramp_weights_and_bounds_verified": True,
            "best_checkpoint_re_evaluated": True,
            "earliest_accuracy_tie_verified": True,
            "latest_matches_final_training_checkpoint": True,
            "test_id_evaluated": False,
            "latest_sha256": digest(root / "latest.pt"),
            "best_sha256": digest(root / "best-ood-accuracy.pt"),
            "summary_sha256": digest(root / "tracking/summary.json"),
        },
    )


def worker(args):
    cfg = read(args.config)
    dataset = Path(cfg["dataset"])
    root = args.output
    assert digest(dataset / "complete.json") == cfg["dataset_complete_sha256"]
    root.mkdir(parents=True, exist_ok=False)
    hashes = bind_sources(
        root,
        [
            Path(__file__).resolve().relative_to(ROOT.resolve()),
            Path("scripts/run_selection_ood_curves.py"),
        ],
    )
    write_json(root / "config.json", cfg)
    own_binding = {
        "sources": hashes,
        "config": cfg,
        "dataset_complete_sha256": cfg["dataset_complete_sha256"],
        "purpose": "Explicit OOD validation selection; latest and earliest best; separate evaluator process",
    }
    write_json(root / "request.json", own_binding)
    child = None
    started = time.perf_counter()
    try:
        data = load(dataset, final=True)
        p, c = fresh_models(cfg, args.device)
        initial = (module_hash(p), module_hash(c))
        command = [
            sys.executable,
            "-m",
            "experiments.object_selection.cycle_experiment",
            "--dataset",
            str(dataset),
            "--config",
            str(root / "config.json"),
            "--output",
            str(root / "training"),
            "--mode",
            "expected",
            "--device",
            args.device,
        ]
        with (root / "training.log").open("x") as log:
            child = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
            )
            status(root, "starting", trainer_pid=child.pid, command=command)
            wait_for(root / "training/initial-verification.json", child)
            recorded = read(root / "training/initial-verification.json")
            assert initial == (recorded["producer_hash"], recorded["consumer_hash"])
            assert recorded["inherited_updates"] == recorded["initial_adam_age"] == 0
            train_binding = read(root / "training/request.json")
            train_cfg = read(root / "training/config.json")
            tracker = OODTracker(root, cfg, own_binding, data)
            tracker.observe(0, p, c, None)
            sampler = BatchSchedule(
                len(data["train_fit"]) + len(data["train_outer_query"]),
                cfg["batch_size"],
                seed_for("task-order", cfg["seed"]),
            )
            sampler_age = 0
            for age in range(
                cfg["snapshot_interval"], cfg["joint_updates"] + 1, cfg["snapshot_interval"]
            ):
                path = root / "training" / f"recovery-step-{age}.pt"
                wait_for(path, child)
                sha = digest(path)
                snapshot = torch.load(path, map_location="cpu", weights_only=False)
                assert snapshot["total_update"] == snapshot["additional_update"] == age
                assert (
                    snapshot["model_config"] == train_cfg and snapshot["binding"] == train_binding
                )
                assert {int(v["step"]) for v in snapshot["optimiser"]["state"].values()} == {age}
                assert math.isclose(
                    snapshot["optimiser"]["param_groups"][0]["lr"],
                    update_learning_rate(cfg, age, cfg["joint_updates"]),
                    rel_tol=1e-12,
                )
                while sampler_age < age:
                    sampler.next()
                    sampler_age += 1
                assert sampler.offset == snapshot["schedule"]["offset"]
                assert torch.equal(sampler.order, snapshot["schedule"]["order"])
                assert torch.equal(sampler.rng.get_state(), snapshot["schedule"]["rng"])
                for part, model in [("producer", p), ("consumer", c)]:
                    assert all(torch.isfinite(v).all() for v in snapshot[part].values())
                    model.load_state_dict(snapshot[part])
                tracker.observe(age, p, c, sha)
                assert digest(path) == sha
            code = child.wait()
        if code:
            raise RuntimeError(f"Trainer failed with exit {code}")
        finish_worker(root, cfg, tracker, p, c)
        verify_sources(root, hashes)
        status(
            root,
            "complete",
            updates=cfg["joint_updates"],
            points=len(tracker.curve),
            best_update=tracker.best["updates"],
            best_ood_accuracy=tracker.best["test_ood"]["identity"]["accuracy"],
            latest_ood_accuracy=tracker.curve[-1]["test_ood"]["identity"]["accuracy"],
            wall_seconds=time.perf_counter() - started,
        )
    except BaseException:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


def grid_report(root, jobs):
    rows = []
    for job in jobs:
        path = root / job["label"]
        summary = read(path / "tracking/summary.json")
        assert read(path / "verification.json")["passed"]
        best, latest = summary["best"], summary["latest"]
        rows.append(
            {
                "label": job["label"],
                "slots": job["slots"],
                "alphabet": job["alphabet"],
                "seed": job["seed"],
                "best_update": best["updates"],
                "best_ood_accuracy": best["test_ood"]["identity"]["accuracy"],
                "latest_ood_accuracy": latest["test_ood"]["identity"]["accuracy"],
                "best_id_accuracy": best["val_id"]["identity"]["accuracy"],
                "latest_id_accuracy": latest["val_id"]["identity"]["accuracy"],
                "latest_cross_entropy": latest["test_ood"]["identity"]["cross_entropy"],
                "best_checkpoint": str(path / "best-ood-accuracy.pt"),
                "latest_checkpoint": str(path / "latest.pt"),
            }
        )
    write_json(root / "results.json", rows)
    cells = sorted({(r["slots"], r["alphabet"]) for r in rows})
    aggregates = []
    for s, a in cells:
        cell = [r for r in rows if (r["slots"], r["alphabet"]) == (s, a)]
        item = {"slots": s, "alphabet": a, "seeds": len(cell)}
        for metric in ["best_ood_accuracy", "latest_ood_accuracy"]:
            values = [r[metric] for r in cell]
            item[metric + "_mean"] = float(np.mean(values))
            item[metric + "_sd"] = float(np.std(values, ddof=1)) if len(cell) > 1 else 0.0
        aggregates.append(item)
    write_json(root / "aggregate.json", aggregates)
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    slots = sorted({s for s, a in cells})
    alphabet = sorted({a for s, a in cells})
    for ax, metric, title in zip(
        axes,
        ["latest_ood_accuracy", "best_ood_accuracy"],
        ["Latest OOD validation accuracy", "Best OOD validation accuracy (selected)"],
    ):
        matrix = np.full((len(slots), len(alphabet)), np.nan)
        for r in aggregates:
            matrix[slots.index(r["slots"]), alphabet.index(r["alphabet"])] = (
                100 * r[metric + "_mean"]
            )
        im = ax.imshow(
            np.ma.masked_invalid(matrix), vmin=0, vmax=100, cmap="viridis", aspect="auto"
        )
        for i in range(len(slots)):
            for j in range(len(alphabet)):
                if np.isfinite(matrix[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{matrix[i, j]:.1f}",
                        ha="center",
                        va="center",
                        color="white" if matrix[i, j] < 55 else "black",
                    )
        ax.set_xticks(range(len(alphabet)), alphabet)
        ax.set_yticks(range(len(slots)), slots)
        ax.set_xlabel("Alphabet size")
        ax.set_ylabel("Slots")
        ax.set_title(title)
    fig.colorbar(im, ax=axes, label="Mean accuracy (%)")
    save_figure(
        fig,
        root / "grid.pdf",
        title="Discrete grid: complete seeds; OOD used for validation selection",
        data=rows,
    )
    fig.savefig(root / "grid.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def campaign(args):
    spec = read(args.config)
    recipe = read(Path(spec["recipe"]))
    assert digest(Path(spec["recipe"])) == spec["recipe_sha256"]
    validate_spec(spec, recipe)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "configs").mkdir()
    (root / "logs").mkdir()
    files = [
        args.config,
        Path(spec["recipe"]),
        Path(__file__).resolve().relative_to(ROOT.resolve()),
        Path("scripts/run_selection_ood_curves.py"),
    ]
    hashes = bind_sources(root, files)
    cells = spec["cells"] if not args.smoke else [spec["cells"][1], spec["cells"][-1]]
    seeds = spec["seeds"] if not args.smoke else [0]
    jobs = []
    for cell in cells:
        for seed in seeds:
            label = f"{cell['label']}-seed{seed}"
            cfg = job_config(recipe, cell, seed, args.smoke)
            path = root / "configs" / f"{label}.json"
            write_json(path, cfg)
            jobs.append(
                {
                    **cell,
                    "label": label,
                    "seed": seed,
                    "config": str(path),
                    "config_sha256": digest(path),
                }
            )
    write_json(
        root / "request.json",
        {
            "spec": spec,
            "sources": hashes,
            "jobs": jobs,
            "smoke": args.smoke,
            "dataset_complete_sha256": recipe["dataset_complete_sha256"],
            "total_updates": sum(read(j["config"])["joint_updates"] for j in jobs),
        },
    )
    active = {}
    done = []
    pending = list(jobs)
    failed = []
    started = time.perf_counter()
    try:
        while pending or active:
            for device in spec["devices"]:
                if device in active or not pending:
                    continue
                verify_sources(root, hashes)
                job = pending.pop(0)
                assert digest(job["config"]) == job["config_sha256"]
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--config",
                    job["config"],
                    "--output",
                    str(root / job["label"]),
                    "--device",
                    f"cuda:{device}",
                ]
                log = (root / "logs" / f"{job['label']}.log").open("x")
                child = subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                )
                active[device] = (child, log, job)
            for device, (child, log, job) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                log.close()
                del active[device]
                if code or read(root / job["label"] / "status.json")["stage"] != "complete":
                    failed.append({**job, "exit_code": code})
                else:
                    done.append(job["label"])
            status(
                root,
                "running",
                completed=done,
                failed=failed,
                pending=[j["label"] for j in pending],
                active=[
                    {"device": d, "pid": p.pid, "label": j["label"]}
                    for d, (p, l, j) in active.items()
                ],
                total=len(jobs),
            )
            if active:
                time.sleep(2)
        verify_sources(root, hashes)
        if failed:
            raise RuntimeError(f"{len(failed)} failed jobs retained; no complete aggregate")
        grid_report(root, jobs)
        status(
            root,
            "complete",
            completed=done,
            total=len(jobs),
            wall_seconds=time.perf_counter() - started,
            smoke=args.smoke,
        )
    except BaseException:
        for child, log, job in active.values():
            if child.poll() is None:
                child.terminate()
            log.close()
        status(
            root,
            "failed_or_interrupted",
            completed=done,
            failed=failed,
            pending=[j["label"] for j in pending],
            traceback=traceback.format_exc(),
        )
        raise


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    def interrupted(signum, frame):
        raise InterruptedError(
            f"Received signal {signum}; retain partial outputs and stop owned children"
        )

    signal.signal(signal.SIGTERM, interrupted)
    torch.set_num_threads(1)
    worker(args) if args.worker else campaign(args)


if __name__ == "__main__":
    main()
