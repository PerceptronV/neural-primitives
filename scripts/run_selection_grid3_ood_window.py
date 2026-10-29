"""Replay the discrete grid3 recipe and audit a prespecified OOD checkpoint window."""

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

from experiments.object_selection.continue_training import update_learning_rate
from experiments.object_selection.cycle_experiment import fresh_models
from experiments.object_selection.data import digest, load
from experiments.object_selection.run import ROOT, sources, status
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.core import BatchSchedule
from scripts.run_selection_ood_curves import measure


def read(path):
    return json.loads(Path(path).read_text())


def evaluation_ages(cfg):
    start, interval, total = cfg["curve_start"], cfg["curve_interval"], cfg["joint_updates"]
    if (
        type(start) is not int
        or start < 0
        or any(type(x) is not int or x < 1 for x in [interval, total, cfg["snapshot_interval"]])
    ):
        raise ValueError("Non-negative start and positive integer intervals/total required")
    if start > total or (total - start) % interval:
        raise ValueError("Requested window must include the fixed final endpoint")
    ages = list(range(start, total + 1, interval))
    if any(age % cfg["snapshot_interval"] for age in ages):
        raise ValueError("Every requested age needs an archived snapshot")
    return ages


def verify_replay_recipe(cfg, original):
    # Only recording/presentation changes; retain every optimisation parameter.
    allowed = {
        "experiment",
        "condition_label",
        "comparison",
        "save_interval",
        "snapshot_interval",
        "curve_start",
        "curve_interval",
        "curve_reference",
        "curve_reference_sha256",
    }
    differences = {k for k in set(cfg) | set(original) if cfg.get(k) != original.get(k)}
    if not differences <= allowed:
        raise ValueError(f"Replay would change training: {sorted(differences - allowed)}")
    return sorted(differences)


def reconstruct_initial(cfg, recorded, device):
    """Require exact recorded parameter identities before measuring update zero."""
    p, c = fresh_models(cfg, device)
    if (module_hash(p), module_hash(c)) != (recorded["producer_hash"], recorded["consumer_hash"]):
        raise ValueError("Reconstructed initial model hashes differ from the training record")
    return p, c


def evaluate_window(run, output, cfg, reference, dataset, device, smoke=False):
    output.mkdir(parents=True, exist_ok=False)
    ages = evaluation_ages(cfg)
    binding = read(run / "request.json")
    assert read(run / "status.json")["stage"] == "complete"
    assert digest(dataset / "complete.json") == binding["dataset_complete_sha256"]
    assert all(
        digest(ROOT / k) == digest(run / "sources" / k) == v for k, v in binding["sources"].items()
    )
    saved_cfg = read(run / "config.json")
    expected_initial = read(reference / "initial-verification.json")
    initial = read(run / "initial-verification.json")
    assert all(
        initial[k] == expected_initial[k] for k in ["producer_hash", "consumer_hash", "order_seed"]
    )
    assert initial["inherited_updates"] == initial["initial_adam_age"] == 0
    all_ages = list(
        range(cfg["snapshot_interval"], cfg["joint_updates"] + 1, cfg["snapshot_interval"])
    )
    assert sorted(int(p.stem.split("-")[-1]) for p in run.glob("recovery-step-*.pt")) == all_ages
    data = load(dataset, final=True)
    for split in ["val_id", "test_ood"]:
        write_json(output / f"{split}-records.json", list(data[split].record_ids))
    p, c = reconstruct_initial(cfg, initial, device)
    sampler = BatchSchedule(
        len(data["train_fit"]) + len(data["train_outer_query"]),
        cfg["batch_size"],
        seed_for("task-order", cfg["seed"]),
    )
    sampler_age = 0
    rows = []
    for age in ages:
        if age == 0:
            path = run / "initial-verification.json"
            sha = digest(path)
        else:
            path = run / f"recovery-step-{age}.pt"
            sha = digest(path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            assert saved["total_update"] == saved["additional_update"] == age
            assert saved["model_config"] == saved_cfg and saved["binding"] == binding
            assert saved["inherited_costs"] == {"updates": 0}
            assert {int(v["step"]) for v in saved["optimiser"]["state"].values()} == {age}
            assert (
                abs(
                    saved["optimiser"]["param_groups"][0]["lr"]
                    - update_learning_rate(cfg, age, cfg["joint_updates"])
                )
                < 1e-12
            )
            while sampler_age < age:
                sampler.next()
                sampler_age += 1
            state = saved["schedule"]
            assert sampler.offset == state["offset"] and torch.equal(sampler.order, state["order"])
            assert torch.equal(sampler.rng.get_state(), state["rng"])
            for part, model in [("producer", p), ("consumer", c)]:
                assert all(torch.isfinite(v).all() for v in saved[part].values())
                model.load_state_dict(saved[part])
        before = module_hash(p), module_hash(c)
        row = {
            "updates": age,
            "snapshot_sha256": sha if age else None,
            "initial_verification_sha256": sha if age == 0 else None,
        }
        for split in ["val_id", "test_ood"]:
            row[split] = measure(p, c, data[split], output / f"step-{age}-{split}-trials.npz")
        assert before == (module_hash(p), module_hash(c))
        assert all(t.grad is None for model in [p, c] for t in model.parameters())
        assert digest(path) == sha
        rows.append(row)
        write_json(output / "curve.json", rows)
        status(output, "evaluating", update=age, completed=len(rows), requested=len(ages))
    final = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert all(
        torch.equal(v, saved[part][k])
        for part in ["producer", "consumer"]
        for k, v in final[part].items()
    )
    own = np.load(run / "validation-trials.npz")
    measured = np.load(output / f"step-{cfg['joint_updates']}-val_id-trials.npz")
    assert np.array_equal(own["identity_predicted"], measured["identity_predicted"])
    original = torch.load(reference / "checkpoint.pt", map_location="cpu", weights_only=False)
    same = (
        None
        if smoke
        else all(
            torch.equal(v, original[part][k])
            for part in ["producer", "consumer"]
            for k, v in final[part].items()
        )
    )
    reference_report = None
    maximum_difference = None
    if not smoke:
        maximum_difference = {
            part: max(float((v - original[part][k]).abs().max()) for k, v in final[part].items())
            for part in ["producer", "consumer"]
        }
        p.load_state_dict(original["producer"])
        c.load_state_dict(original["consumer"])
        before = module_hash(p), module_hash(c)
        reference_report = measure(
            p, c, data["test_ood"], output / "original-final-test_ood-trials.npz"
        )
        assert before == (module_hash(p), module_hash(c))
    summary = {
        "curve": rows,
        "requested_ages": ages,
        "seed": cfg["seed"],
        "original_parameters_exactly_reproduced": same,
        "maximum_parameter_difference": maximum_difference,
        "original_final_ood": reference_report,
        "original_checkpoint_sha256": digest(reference / "checkpoint.pt"),
        "repeat_checkpoint_sha256": digest(run / "checkpoint.pt"),
        "same_initial_hashes_and_sampler": True,
        "all_snapshot_sampler_states_replayed": True,
        "fixed_endpoint": cfg["joint_updates"],
        "test_id_evaluated": False,
        "zero_reconstructed_with_exact_recorded_hashes": 0 in ages,
        "smoke": smoke,
        "scope": "Complete fixed OOD development set at prespecified ages; cross-entropy in nats; no OOD updates or checkpoint selection",
    }
    write_json(output / "summary.json", summary)
    plot_rows = []
    for row in rows:
        plot_rows.append(
            {
                "updates": row["updates"],
                "ood_cross_entropy": row["test_ood"]["identity"]["cross_entropy"],
                "ood_accuracy": row["test_ood"]["identity"]["accuracy"],
                "ood_correct": row["test_ood"]["identity"]["correct"],
                "ood_records": row["test_ood"]["identity"]["records"],
                "id_cross_entropy": row["val_id"]["identity"]["cross_entropy"],
                "id_accuracy": row["val_id"]["identity"]["accuracy"],
                "ood_no_code_cross_entropy": row["test_ood"]["no_code"]["cross_entropy"],
                "original_final_ood_cross_entropy": None
                if reference_report is None
                else reference_report["identity"]["cross_entropy"],
            }
        )
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = [r["updates"] for r in plot_rows]
    axes[0].plot(
        x,
        [r["ood_cross_entropy"] for r in plot_rows],
        "o-",
        color="#2563eb",
        label="Repeat: archived checkpoints",
    )
    axes[1].plot(x, [100 * r["ood_accuracy"] for r in plot_rows], "o-", color="#0f766e")
    if reference_report is not None:
        axes[0].scatter(
            [x[-1]],
            [reference_report["identity"]["cross_entropy"]],
            marker="*",
            s=110,
            color="#c2410c",
            label="Original final checkpoint",
            zorder=5,
        )
        axes[1].scatter(
            [x[-1]],
            [100 * reference_report["identity"]["accuracy"]],
            marker="*",
            s=110,
            color="#c2410c",
            zorder=5,
        )
    axes[0].set_ylabel("OOD mean task cross-entropy (nats)")
    axes[1].set_ylabel("OOD accuracy (%)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("OOD loss at every requested checkpoint")
    axes[1].set_title("Same fixed OOD records; all failures retained")
    axes[1].set_ylim(0, 100)
    for ax in axes:
        ax.set_xlabel("Optimiser update")
        ax.set_xticks(sorted(set(x[:: max(2, len(x) // 8)] + [x[-1]])))
        ax.tick_params(axis="x", rotation=30)
    save_figure(
        fig,
        output / "ood-window.pdf",
        title=f"Discrete 16×8 ramped auxiliaries, seed {cfg['seed']}: fixed OOD diagnostic window",
        data=plot_rows,
    )
    fig.savefig(output / "ood-window.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    assert all(digest(ROOT / k) == v for k, v in binding["sources"].items())
    write_json(
        output / "verification.json",
        {
            "passed": True,
            "complete_requested_window": True,
            "model_weights_unchanged_by_evaluation": True,
            "summary_sha256": digest(output / "summary.json"),
            "curve_sha256": digest(output / "curve.json"),
        },
    )
    status(output, "complete", checkpoints=len(rows))


def evaluate_existing(args, cfg, reference, dataset):
    """Extend a completed trajectory without launching any optimiser updates."""
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    run = args.evaluate_existing
    recorded = read(run / "config.json")
    recorded.pop("cycle_mode", None)
    changes = verify_replay_recipe(cfg, recorded)
    files = [
        args.config,
        Path(__file__).resolve().relative_to(ROOT.resolve()),
        Path("scripts/run_selection_ood_curves.py"),
    ]
    hashes = sources() | {str(p): digest(p) for p in files}
    for name, sha in hashes.items():
        dest = root / "sources" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
        assert digest(dest) == sha
    write_json(
        root / "request.json",
        {
            "config": cfg,
            "sources": hashes,
            "evaluated_run": str(run),
            "training_request_sha256": digest(run / "request.json"),
            "training_config_sha256": digest(run / "config.json"),
            "allowed_changes": changes,
            "requested_ages": evaluation_ages(cfg),
            "additional_training_updates": 0,
        },
    )
    started = time.perf_counter()
    try:
        status(root, "evaluating_existing")
        evaluate_window(run, root / "curve", cfg, reference, dataset, args.device)
        assert all(digest(ROOT / k) == digest(root / "sources" / k) == v for k, v in hashes.items())
        status(
            root,
            "complete",
            wall_seconds=time.perf_counter() - started,
            additional_training_updates=0,
        )
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--evaluate-existing", type=Path)
    ap.add_argument("--curve-start", type=int)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = read(args.config)
    reference = Path(cfg["curve_reference"])
    assert digest(reference / "checkpoint.pt") == cfg["curve_reference_sha256"]
    original = read(reference / "config.json")
    # Trainer resolves these fields without changing the original declared method.
    original.pop("cycle_mode", None)
    changes = verify_replay_recipe(cfg, original)
    if args.evaluate_existing is not None:
        if args.smoke:
            ap.error("Existing-checkpoint evaluation cannot change the training budget for a smoke")
        if args.curve_start is not None:
            cfg["curve_start"] = args.curve_start
        evaluation_ages(cfg)
        dataset = Path(cfg["dataset"])
        assert digest(dataset / "complete.json") == cfg["dataset_complete_sha256"]
        evaluate_existing(args, cfg, reference, dataset)
        return
    if args.curve_start is not None:
        ap.error("--curve-start requires --evaluate-existing")
    assert evaluation_ages(cfg) == list(range(5000, 6401, 100))
    if args.smoke:
        cfg.update(
            joint_updates=8,
            cycle_ramp_updates=8,
            save_interval=2,
            snapshot_interval=2,
            diagnostic_interval=4,
            curve_start=4,
            curve_interval=2,
        )
        cfg["lr_schedule"] = {**cfg["lr_schedule"], "warmup_updates": 2}
    dataset = Path(cfg["dataset"])
    assert digest(dataset / "complete.json") == cfg["dataset_complete_sha256"]
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    extra = [
        args.config,
        Path(__file__).resolve().relative_to(ROOT.resolve()),
        Path("scripts/run_selection_ood_curves.py"),
    ]
    hashes = sources() | {str(p): digest(p) for p in extra}
    for name, sha in hashes.items():
        dest = root / "sources" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
        assert digest(dest) == sha
    resolved = root / "training-config.json"
    write_json(resolved, cfg)
    resolved_sha = digest(resolved)
    write_json(
        root / "request.json",
        {
            "sources": hashes,
            "config": cfg,
            "resolved_config_sha256": resolved_sha,
            "allowed_changes": changes,
            "reference": str(reference),
            "smoke": args.smoke,
            "pid": os.getpid(),
            "requested_ages": evaluation_ages(cfg),
        },
    )

    def verify():
        assert all(digest(ROOT / k) == digest(root / "sources" / k) == v for k, v in hashes.items())
        assert digest(resolved) == resolved_sha
        assert digest(dataset / "complete.json") == cfg["dataset_complete_sha256"]
        assert digest(reference / "checkpoint.pt") == cfg["curve_reference_sha256"]

    started = time.perf_counter()
    try:
        verify()
        command = [
            sys.executable,
            "-m",
            "experiments.object_selection.cycle_experiment",
            "--dataset",
            str(dataset),
            "--config",
            str(resolved),
            "--mode",
            "expected",
            "--output",
            str(root / "repeat"),
            "--device",
            args.device,
        ]
        with (root / "logs/training.log").open("x") as log:
            child = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
            )
            status(root, "training", child_pid=child.pid, command=command)
            code = child.wait()
        if code:
            raise RuntimeError(f"Repeat training exited {code}; partial outputs retained")
        verify()
        status(root, "evaluating_window")
        evaluate_window(
            root / "repeat", root / "curve", cfg, reference, dataset, args.device, args.smoke
        )
        verify()
        status(root, "complete", wall_seconds=time.perf_counter() - started)
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
