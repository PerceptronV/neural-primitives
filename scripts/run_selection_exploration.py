"""Bounded, source-bound schedule development and matched noise sweeps."""

from __future__ import annotations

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
from experiments.object_selection.data import digest
from experiments.object_selection.run import ROOT, sources
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json

CONDITIONS = ("schedule_6k", "schedule_12k", "gumbel_12k")
NOISE_CONDITIONS = ("noise_none", "noise_gumbel", "noise_gaussian")
CONSTANT_CONDITIONS = ("normalised_constant",)
SCALE_CONDITIONS = ("score_scale_01", "score_scale_05", "score_scale_10")
PAIR_COVER_CONDITIONS = ("pair_cover_resident",)


def should_explore(rows):
    expected = {(condition, seed) for condition in CONDITIONS[:2] for seed in range(3)}
    actual = [(r["condition"], r["seed"]) for r in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Incomplete or duplicate schedule comparison")
    return not all(r["correct"] == r["records"] for r in rows if r["condition"] == "schedule_12k")


def audit_run(output, condition, seed, expected_ids, bound):
    report = json.loads((output / "training.json").read_text())
    status = json.loads((output / "status.json").read_text())
    request = json.loads((output / "request.json").read_text())
    if request["sources"] != {
        k: v for k, v in bound.items() if not k.startswith(("configs/", "scripts/"))
    }:
        raise ValueError("Worker source binding differs from queue")
    if status["stage"] != "complete":
        raise ValueError("Worker did not complete")
    ids = json.loads((output / "validation-records.json").read_text())
    if ids != expected_ids or len(ids) != len(set(ids)):
        raise ValueError("Missing, duplicate or foreign validation records")
    trials = np.load(output / "validation-trials.npz")
    for key in ("identity", "no_code"):
        correct = trials[f"{key}_predicted"] == trials["target"]
        if len(correct) != len(ids) or not np.array_equal(correct, trials[f"{key}_correct"]):
            raise ValueError("Incomplete validation outcomes")
        if int(correct.sum()) != report[key]["correct"]:
            raise ValueError("Outcome count differs from report")
    saved = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
    recovery = torch.load(output / "recovery.pt", map_location="cpu", weights_only=False)
    steps = saved["config"]["joint_updates"]
    assert report["selected_update"] == recovery["total_update"] == steps
    assert len(recovery["optimiser"]["state"]) == 26
    assert all(int(s["step"]) == steps for s in recovery["optimiser"]["state"].values())
    for name in ("producer", "consumer"):
        assert all(torch.equal(t, recovery[name][k]) for k, t in saved[name].items())
    assert recovery["learning_rate_schedule"]["applied_learning_rate"] == update_learning_rate(
        saved["config"], steps, steps
    )
    assert all(
        group["lr"] == update_learning_rate(saved["config"], steps, steps)
        for group in recovery["optimiser"]["param_groups"]
    )
    assert recovery["exploration"]["scale"] == 0
    if saved["config"].get("exploration") is not None:
        assert recovery["exploration"]["rng_state"] is not None
    trace = json.loads((output / "training-code-usage.json").read_text())
    assert len(trace) == steps // 500 + 1
    for row in trace:
        assert row["gradient_diagnostic"]["all_gradients_finite"]
        if saved["config"].get("score_normalisation") == "slot_layernorm":
            assert row["gradient_diagnostic"]["logit_abs_max"] <= (
                (saved["config"]["alphabet"] - 1) ** 0.5 * saved["config"].get("score_scale", 1.0)
                + 1e-5
            )
        if row["additional_update"] >= 9000:
            assert row["exploration_scale"] == 0
    return {
        "condition": condition,
        "seed": seed,
        "records": len(ids),
        "correct": report["identity"]["correct"],
        "accuracy": report["identity"]["exact_accuracy"],
        "no_code_correct": report["no_code"]["correct"],
        "passed": report["passed"],
        "updates": steps,
        "training_seconds": report["costs"]["elapsed_seconds"],
        "codes": report["code_usage"],
        "initialisation": json.loads((output / "initial-verification.json").read_text()),
        "checkpoint_sha256": digest(output / "checkpoint.pt"),
        "final_training_probe": trace[-1],
    }


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--noise-sweep",
        action="store_true",
        help="Run all three normalised noise arms, without conditional staging",
    )
    mode.add_argument(
        "--constant-lr-ablation",
        action="store_true",
        help="Run three normalised no-noise seeds at constant learning rate",
    )
    mode.add_argument(
        "--score-scale-sweep",
        action="store_true",
        help="Run normalised score scales 0.1, 0.5 and 1 at constant learning rate",
    )
    mode.add_argument(
        "--pair-cover-resident",
        action="store_true",
        help="Run three fresh seeds of the selected scheduled recipe on the pair-cover corpus",
    )
    args = ap.parse_args()
    unconditional = (
        args.noise_sweep
        or args.constant_lr_ablation
        or args.score_scale_sweep
        or args.pair_cover_resident
    )
    conditions = (
        PAIR_COVER_CONDITIONS
        if args.pair_cover_resident
        else SCALE_CONDITIONS
        if args.score_scale_sweep
        else CONSTANT_CONDITIONS
        if args.constant_lr_ablation
        else NOISE_CONDITIONS
        if args.noise_sweep
        else CONDITIONS
    )
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    bound = sources()
    for relative in [
        "scripts/run_selection_exploration.py",
        *[f"configs/object_selection/{c}_v1.json" for c in conditions],
    ]:
        bound[relative] = digest(ROOT / relative)
    complete_hash = digest(args.dataset / "complete.json")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if args.pair_cover_resident and manifest["schema"] != "object-selection-pair-cover-v1":
        raise ValueError("Pair-cover resident training requires the verified pair-cover dataset")
    expected_ids = [r["id"] for r in manifest["splits"]["val_id"]]
    started = time.perf_counter()
    write_json(
        args.output / "request.json",
        {
            "sources": bound,
            "dataset_complete_sha256": complete_hash,
            "pid": os.getpid(),
            "conditions": conditions,
            "noise_sweep": args.noise_sweep,
            "constant_lr_ablation": args.constant_lr_ablation,
            "score_scale_sweep": args.score_scale_sweep,
            "pair_cover_resident": args.pair_cover_resident,
            "seeds": [0, 1, 2],
            "conditional_rule": "none; run every registered arm"
            if unconditional
            else "run exploration unless all three 12k schedule runs are 100% ID",
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "final_tests_evaluated": False,
        },
    )
    for relative in bound:
        dest = args.output / "sources" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, dest)
    rows, active = [], {}

    def verify_sources():
        for relative, expected in bound.items():
            if digest(ROOT / relative) != expected:
                raise ValueError(f"Queued source/config changed: {relative}")
        if digest(args.dataset / "complete.json") != complete_hash:
            raise ValueError("Queued dataset binding changed")

    def progress(stage, **extra):
        write_json(
            args.output / "status.json",
            {
                "stage": stage,
                "pid": os.getpid(),
                "elapsed_seconds": time.perf_counter() - started,
                "completed": [
                    {
                        k: v
                        for k, v in r.items()
                        if k not in ("initialisation", "final_training_probe")
                    }
                    for r in rows
                ],
                "active": [
                    {"device": d, "pid": item[0].pid, "condition": item[1], "seed": item[2]}
                    for d, item in active.items()
                ],
                **extra,
            },
        )

    def phase(conditions):
        pending = [(c, s) for s in range(3) for c in conditions]
        while pending or active:
            for device in range(2):
                if pending and device not in active:
                    verify_sources()
                    condition, seed = pending.pop(0)
                    output = args.output / f"{condition}-seed{seed}"
                    log = (args.output / f"{condition}-seed{seed}.stdout").open("x")
                    command = [
                        sys.executable,
                        "-m",
                        "experiments.object_selection.estimator_comparison",
                        "--dataset",
                        str(args.dataset),
                        "--output",
                        str(output),
                        "--config",
                        f"configs/object_selection/{condition}_v1.json",
                        "--estimator",
                        "softmax",
                        "--seed",
                        str(seed),
                        "--device",
                        f"cuda:{device}",
                    ]
                    proc = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env={**os.environ, "OMP_NUM_THREADS": "1"},
                    )
                    active[device] = (proc, condition, seed, output, log, time.perf_counter())
            progress(
                "pair_cover_resident"
                if args.pair_cover_resident
                else "score_scale_sweep"
                if args.score_scale_sweep
                else "constant_lr_ablation"
                if args.constant_lr_ablation
                else "noise_sweep"
                if args.noise_sweep
                else (
                    "schedule_comparison"
                    if "schedule_6k" in conditions
                    else "exploration_comparison"
                )
            )
            time.sleep(1)
            for device, item in list(active.items()):
                proc, condition, seed, output, log, run_started = item
                code = proc.poll()
                if code is not None:
                    log.close()
                    del active[device]
                    if code:
                        raise RuntimeError(
                            f"{condition} seed{seed} exited {code}; retain stdout/partial run"
                        )
                    row = audit_run(output, condition, seed, expected_ids, bound)
                    row["process_seconds"] = time.perf_counter() - run_started
                    peers = [r for r in rows if r["seed"] == seed]
                    for peer in peers:
                        assert row["initialisation"] == peer["initialisation"]
                    rows.append(row)
                    write_json(args.output / "audited-results.json", rows)

    try:
        if unconditional:
            phase(conditions)
            explore = args.noise_sweep
        else:
            phase(CONDITIONS[:2])
            explore = should_explore(rows)
            write_json(
                args.output / "phase-decision.json",
                {
                    "run_exploration": explore,
                    "schedule_results": [
                        {
                            "condition": r["condition"],
                            "seed": r["seed"],
                            "correct": r["correct"],
                            "records": r["records"],
                        }
                        for r in rows
                    ],
                },
            )
            if explore:
                phase(CONDITIONS[2:])
        verify_sources()
        summary = {
            "runs": rows,
            "exploration_executed": explore,
            "final_tests_evaluated": False,
            "elapsed_seconds": time.perf_counter() - started,
            "conditions": {},
        }
        for condition in conditions:
            subset = sorted(
                [r for r in rows if r["condition"] == condition], key=lambda r: r["seed"]
            )
            if not subset:
                continue
            values = [r["accuracy"] for r in subset]
            summary["conditions"][condition] = {
                "correct": [r["correct"] for r in subset],
                "mean_accuracy": float(np.mean(values)),
                "min_accuracy": min(values),
                "max_accuracy": max(values),
            }
        write_json(args.output / "summary.json", summary)
        plt = use_headless()
        fig, ax = plt.subplots(figsize=(7, 4))
        plot_rows = []
        for i, condition in enumerate(summary["conditions"]):
            subset = sorted(
                [r for r in rows if r["condition"] == condition], key=lambda r: r["seed"]
            )
            ax.scatter([i] * len(subset), [100 * r["accuracy"] for r in subset], label=condition)
            for r in subset:
                plot_rows.append(
                    {
                        "condition": condition,
                        "seed": r["seed"],
                        "correct": r["correct"],
                        "records": r["records"],
                        "accuracy_percent": 100 * r["accuracy"],
                    }
                )
        ax.set_xticks(range(len(summary["conditions"])), list(summary["conditions"]))
        ax.axhline(90, linestyle="--", color="grey")
        ax.set_ylim(0, 101)
        ax.set_ylabel("Final deterministic ID-validation accuracy (%)")
        fig.tight_layout()
        save_figure(
            fig,
            args.output / "id-comparison.pdf",
            title="Pair-cover resident training, three seeds"
            if args.pair_cover_resident
            else "Normalised score scale comparison, three seeds"
            if args.score_scale_sweep
            else "Normalised-score constant learning rate, three seeds"
            if args.constant_lr_ablation
            else "Normalised-score noise comparison, three seeds"
            if args.noise_sweep
            else "Scheduled duration and conditional exploration, three seeds",
            data=plot_rows,
            close=True,
        )
        progress("complete", exploration_executed=explore)
    except BaseException as exc:
        for proc, *_ in active.values():
            proc.terminate()
        progress(
            "failed_or_interrupted",
            error=repr(exc),
            traceback=traceback.format_exc(),
            censoring="Any active children terminated; all partial files retained",
        )
        raise


if __name__ == "__main__":
    main()
