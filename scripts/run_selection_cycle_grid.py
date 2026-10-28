"""Bounded, immutable warm-cycle architecture grid with matched continuations."""

import argparse
import html
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest
from experiments.object_selection.run import ROOT, sources, status
from experiments.object_selection.warm_cycle import load_parent
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import seed_for, write_json
from language_regularisation.training.core import BatchSchedule

DATASET = Path("runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset")
SPEC = Path("configs/object_selection/cycle_ramp_grid.json")


def read(path):
    return json.loads(Path(path).read_text())


def validate_spec(spec):
    expected = {(s, a) for s in [4, 8, 16, 32] for a in [2, 4, 8, 16, 32]} - {(4, 2)}
    expected.add((32, 64))
    keys = [(c["slots"], c["alphabet"]) for c in spec["cells"]]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Require the exact 20-cell historical grid, excluding 4x2")
    if [k for k, c in zip(keys, spec["cells"]) if "reuse" in c] != [(16, 8)]:
        raise ValueError("Only the completed 16x8 pair is reused")
    for c in spec["cells"]:
        if c["label"] != f"slots{c['slots']}_alphabet{c['alphabet']}":
            raise ValueError("Cell label differs from dimensions")
        for key in ["checkpoint_sha256", "recovery_sha256"]:
            if len(c[key]) != 64 or any(v not in "0123456789abcdef" for v in c[key]):
                raise ValueError("Explicit checkpoint and recovery SHA256 required")


def cell_config(recipe, cell, smoke=False):
    cfg = json.loads(json.dumps(recipe))
    cfg.update(
        slots=cell["slots"],
        alphabet=cell["alphabet"],
        experiment=f"object-selection-cycle-grid-{cell['label']}",
        condition_label=cell["label"],
        comparison="Same-architecture inherited joint model: gradual cycle versus task-only",
        predecessor_checkpoint=str(Path(cell["parent"]) / "checkpoint.pt"),
        predecessor_recovery=str(Path(cell["parent"]) / "recovery.pt"),
        predecessor_sha256=cell["checkpoint_sha256"],
    )
    if smoke:
        cfg.update(
            additional_updates=8,
            joint_updates=24008,
            save_interval=4,
            diagnostic_interval=4,
            diagnostic_records=16,
            cycle_ramp_updates=4,
            selection="Eight-update execution smoke; not a scientific grid endpoint",
        )
        cfg["lr_schedule"]["warmup_updates"] = 2
    return cfg


def audit_cell(cell, root, cfg):
    """Recompute all outcomes, ramp coefficients and inherited sampler evolution."""
    assert read(root / "status.json")["stage"] == "complete"
    report = read(root / "comparison/summary.json")
    verification = read(root / "comparison/verification.json")
    assert verification["passed"]
    assert digest(root / "comparison/summary.json") == verification["comparison_sha256"]
    request = read(root / "request.json")
    # Reused script versions may differ; every frozen source must still verify.
    assert all(digest(root / "sources" / n) == h for n, h in request["sources"].items())
    assert request["config"]["predecessor_sha256"] == cell["checkpoint_sha256"]
    original = torch.load(cfg["predecessor_recovery"], map_location="cpu", weights_only=False)
    state = original["schedule"]
    sampler = BatchSchedule(state["size"], state["batch_size"], seed_for("task-order", 0))
    sampler.order = state["order"].clone()
    sampler.offset = state["offset"]
    sampler.rng.set_state(state["rng"])
    for _ in range(cfg["additional_updates"]):
        sampler.next()
    manifest = read(DATASET / "manifest.json")
    for mode in ["baseline", "expected"]:
        run = root / mode
        ck = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
        rec = torch.load(run / "recovery.pt", map_location="cpu", weights_only=False)
        assert rec["total_update"] == cfg["joint_updates"]
        assert rec["additional_update"] == cfg["additional_updates"]
        assert all(
            int(v["step"]) == cfg["joint_updates"] for v in rec["optimiser"]["state"].values()
        )
        assert torch.equal(rec["schedule"]["order"], sampler.order)
        assert rec["schedule"]["offset"] == sampler.offset
        assert torch.equal(rec["schedule"]["rng"], sampler.rng.get_state())
        assert all(
            torch.equal(v, rec[part][k])
            for part in ["producer", "consumer"]
            for k, v in ck[part].items()
        )
        assert digest(run / "checkpoint.pt") == report["runs"][mode]["checkpoint_sha256"]
        for split in ["val_id", "test_ood"]:
            where = run if split == "val_id" else root / "resident-ood" / mode
            trials = np.load(
                where / ("validation-trials.npz" if split == "val_id" else "trials.npz")
            )
            ids = read(
                where / ("validation-records.json" if split == "val_id" else "record-ids.json")
            )
            rows = manifest["splits"][split]
            assert ids == [r["id"] for r in rows]
            assert np.array_equal(trials["target"], [r["target"] for r in rows])
            for control in ["identity", "no_code"]:
                assert np.array_equal(
                    trials[f"{control}_correct"], trials[f"{control}_predicted"] == trials["target"]
                )
            assert (
                int(trials["identity_correct"].sum())
                == report["runs"][mode]["splits"][split]["correct"]
            )
    history = read(root / "expected/cycle-batch-history.json")
    assert len(history) == cfg["additional_updates"]
    for step, row in enumerate(history, 1):
        fraction = cfg["cycle_initial_fraction"]
        expected = cfg["cycle_weight"] * (
            fraction + (1 - fraction) * min(1, (step - 1) / (cfg["cycle_ramp_updates"] - 1))
        )
        assert row["additional_update"] == step and math.isclose(
            row["cycle_weight"], expected, rel_tol=1e-12
        )
        assert all(
            math.isfinite(row[k])
            for k in ["task_loss", "cycle_loss_mean_token", "weighted_cycle_loss"]
        )
        assert row["weighted_cycle_loss"] == row["cycle_weight"] * row["cycle_loss_mean_token"]
    last = history[-min(500, len(history)) :]
    task_sum = sum(x["task_loss"] for x in last)
    ratio = sum(x["weighted_cycle_loss"] for x in last) / task_sum if task_sum else None
    return {
        "passed": True,
        "full_ordered_trials_checked": True,
        "sampler_replayed": True,
        "all_ramp_weights_verified": True,
        "all_adam_ages": cfg["joint_updates"],
        "comparison_sha256": digest(root / "comparison/summary.json"),
        "final_window_weighted_cycle_to_task_ratio": ratio,
        "maximum_weight": cfg["cycle_weight"],
        "reused": "reuse" in cell,
    }


def result_row(cell, root, audit):
    report = read(root / "comparison/summary.json")
    row = {
        k: cell[k]
        for k in ["label", "slots", "alphabet", "parent_id_correct", "parent_ood_correct"]
    }
    row.update(
        root=str(root),
        reused="reuse" in cell,
        maximum_weight=audit["maximum_weight"],
        final_loss_ratio=audit["final_window_weighted_cycle_to_task_ratio"],
    )
    for mode in ["baseline", "expected"]:
        for split, name in [("val_id", "id"), ("test_ood", "ood")]:
            m = report["runs"][mode]["splits"][split]
            row[f"{mode}_{name}_correct"] = m["correct"]
            row[f"{mode}_{name}_accuracy"] = m["accuracy"]
            row[f"{mode}_{name}_target_agreement"] = m["target_full_code_agreement"]
            row[f"{mode}_{name}_distractor_collisions"] = m["any_distractor_full_code_collision"]
    row["cycle_minus_control_ood_pp"] = 100 * (
        row["expected_ood_accuracy"] - row["baseline_ood_accuracy"]
    )
    row["cycle_minus_parent_ood_pp"] = 100 * (
        row["expected_ood_accuracy"] - cell["parent_ood_correct"] / 1024
    )
    row["paired_category_ci_pp"] = report["paired_ood_difference_vs_baseline"]["expected"][
        "category_bootstrap_95_percentile_pp"
    ]
    row["new_costs"] = (
        report["costs"]
        if "reuse" not in cell
        else {"updates": 0, "record_visits": 0, "training_seconds": 0, "supported_flops": 0}
    )
    return row


def render_grid(root, cells, results, failures, final=False):
    rows = [results[c["label"]] for c in cells if c["label"] in results]
    write_json(
        root / "grid.json",
        {
            "rows": rows,
            "failures": failures,
            "completed": len(rows),
            "total": len(cells),
            "test_id_evaluated": False,
        },
    )
    body = [
        "<!doctype html><meta charset='utf-8'><title>Gradual cycle grid</title>",
        "<style>body{font:16px system-ui;margin:32px;color:#17243b}table{border-collapse:collapse;margin-bottom:32px}td,th{padding:12px;border:1px solid #ccd4df;text-align:center}small{display:block;color:#536174}td.done{background:#e9f2ff}</style>",
        f"<h1>Gradual cycle ramp · {len(rows)}/{len(cells)} cells complete</h1>",
        "<p>Slots on rows; alphabet size on columns. Each entry: ID / OOD accuracy (%). Joint decoder, seed 0, fixed endpoints. 16×8 is reused; 4×2 excluded. OOD is exposed development data.</p>",
    ]
    for mode, title in [
        ("parent", "Original 24k checkpoint"),
        ("baseline", "Task-only continuation"),
        ("expected", "Gradual cycle continuation"),
    ]:
        body.append(
            f"<h2>{title}</h2><table><tr><th>Slots / alphabet</th>"
            + "".join(f"<th>{a}</th>" for a in [2, 4, 8, 16, 32, 64])
            + "</tr>"
        )
        for slots in [4, 8, 16, 32]:
            body.append(f"<tr><th>{slots}</th>")
            for alphabet in [2, 4, 8, 16, 32, 64]:
                label = f"slots{slots}_alphabet{alphabet}"
                cell = next((c for c in cells if c["label"] == label), None)
                if cell is None:
                    text = "Excluded" if (slots, alphabet) == (4, 2) else "—"
                elif mode == "parent":
                    text = f"{100 * cell['parent_id_correct'] / 5824:.2f} / {100 * cell['parent_ood_correct'] / 1024:.2f}"
                elif label in results:
                    r = results[label]
                    text = f"{100 * r[mode + '_id_accuracy']:.2f} / {100 * r[mode + '_ood_accuracy']:.2f}"
                    if mode == "expected":
                        text += (
                            f"<small>{r['cycle_minus_control_ood_pp']:+.2f} pp vs task only</small>"
                        )
                    if r["reused"]:
                        text += "<small>Reused completed pair</small>"
                else:
                    text = "Failed; retained" if label in failures else "Pending"
                body.append(f"<td class='{'done' if label in results else ''}'>{text}</td>")
            body.append("</tr>")
        body.append("</table>")
    if failures:
        body.append("<pre>" + html.escape(json.dumps(failures, indent=2)) + "</pre>")
    temporary = root / "index.tmp"
    temporary.write_text("\n".join(body))
    temporary.replace(root / "index.html")
    if final and rows:
        plt = use_headless()
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        for ax, mode, title in zip(
            axes,
            ["parent", "baseline", "expected"],
            ["Original checkpoint", "Task-only continuation", "Gradual cycle"],
        ):
            matrix = np.full((4, 6), np.nan)
            for row in rows:
                i, j = (
                    [4, 8, 16, 32].index(row["slots"]),
                    [2, 4, 8, 16, 32, 64].index(row["alphabet"]),
                )
                matrix[i, j] = 100 * (
                    row["parent_ood_correct"] / 1024
                    if mode == "parent"
                    else row[mode + "_ood_accuracy"]
                )
            ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues")
            for (i, j), v in np.ndenumerate(matrix):
                if np.isfinite(v):
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        color="white" if v > 65 else "black",
                        fontsize=9,
                    )
            ax.set_xticks(range(6), [2, 4, 8, 16, 32, 64])
            ax.set_yticks(range(4), [4, 8, 16, 32])
            ax.set_xlabel("Alphabet size")
            ax.set_ylabel("Slots")
            ax.set_title(title)
        fig.tight_layout()
        data = [{k: v for k, v in row.items() if not isinstance(v, (list, dict))} for row in rows]
        save_figure(
            fig,
            root / "ood-grid.pdf",
            title="Joint-decoder OOD accuracy: fixed positive cycle ramp",
            data=data,
            close=False,
        )
        fig.savefig(root / "ood-grid.png", dpi=160)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--spec", type=Path, default=SPEC)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    spec = read(args.spec)
    validate_spec(spec)
    recipe = read(spec["recipe"])
    assert digest(spec["recipe"]) == spec["recipe_sha256"]
    cells = spec["cells"]
    if args.smoke:
        cells = [c for c in cells if (c["slots"], c["alphabet"]) in [(8, 2), (32, 64)]]
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    (root / "configs").mkdir()
    paths = [
        Path(__file__).resolve().relative_to(ROOT.resolve()),
        args.spec,
        Path(spec["recipe"]),
        Path("scripts/run_selection_cycle_consistency.py"),
        Path("scripts/report_selection_cycle_consistency.py"),
        Path("scripts/evaluate_selection_longer_ood.py"),
        Path("scripts/analyse_selection_disentanglement.py"),
    ]
    hashes = sources() | {str(p): digest(p) for p in paths}
    for name in hashes:
        target = root / "sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    datahash = digest(DATASET / "complete.json")
    write_json(
        root / "request.json",
        {
            "spec": spec,
            "cells": cells,
            "sources": hashes,
            "smoke": args.smoke,
            "dataset_complete_sha256": datahash,
            "devices": [0, 1],
        },
    )
    results, failures, configs = {}, {}, {}
    lock = threading.Lock()
    started = time.perf_counter()

    def verify():
        assert all(digest(ROOT / n) == h for n, h in hashes.items())
        assert digest(DATASET / "complete.json") == datahash
        for c in cells:
            assert digest(Path(c["parent"]) / "checkpoint.pt") == c["checkpoint_sha256"]
            assert digest(Path(c["parent"]) / "recovery.pt") == c["recovery_sha256"]

    def run(label, arguments):
        verify()
        with (root / "logs" / (label + ".log")).open("x") as log:
            proc = subprocess.Popen(
                [sys.executable, *arguments],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
            )
            write_json(root / (label + "-process.json"), {"pid": proc.pid, "args": arguments})
            code = proc.wait()
        if code:
            raise RuntimeError(f"{label} exited {code}; all outputs retained")
        verify()

    try:
        status(root, "verifying_parents", total=len(cells))
        parent_audits = {}
        for c in cells:
            cfg = cell_config(recipe, c, args.smoke)
            p, consumer, saved, _, audit = load_parent(cfg, DATASET, "cpu")
            assert saved["training"]["identity"]["correct"] == c["parent_id_correct"]
            parent_audits[c["label"]] = audit
            del p, consumer, saved
            configs[c["label"]] = cfg
            write_json(root / "configs" / (c["label"] + ".json"), cfg)
        verify()
        write_json(root / "parent-audit.json", {"passed": True, "parents": parent_audits})
        pending = queue.Queue()
        for c in cells:
            if "reuse" in c:
                previous = Path(c["reuse"]["root"])
                assert (
                    digest(previous / "comparison/summary.json") == c["reuse"]["comparison_sha256"]
                )
                assert digest(previous / "completion-audit.json") == c["reuse"]["audit_sha256"]
                cfg = read(previous / "request.json")["config"]
                for key in [
                    "slots",
                    "alphabet",
                    "additional_updates",
                    "cycle_initial_fraction",
                    "cycle_ramp_updates",
                    "cycle_target_loss_ratio",
                    "learning_rate",
                    "lr_schedule",
                ]:
                    assert cfg[key] == configs[c["label"]][key]
                audit = audit_cell(c, previous, cfg)
                write_json(root / (c["label"] + "-audit.json"), audit)
                results[c["label"]] = result_row(c, previous, audit)
            else:
                pending.put(c)
        render_grid(root, cells, results, failures)

        def worker(gpu):
            while True:
                try:
                    cell = pending.get_nowait()
                except queue.Empty:
                    return
                label = cell["label"]
                try:
                    calibration = root / "calibration" / label
                    run(
                        label + "-calibration",
                        [
                            "-m",
                            "experiments.object_selection.warm_cycle",
                            "--dataset",
                            str(DATASET),
                            "--config",
                            str(root / "configs" / (label + ".json")),
                            "--output",
                            str(calibration),
                            "--device",
                            f"cuda:{gpu}",
                            "--calibrate",
                        ],
                    )
                    calibrated = calibration / "calibrated-config.json"
                    run(
                        label,
                        [
                            "scripts/run_selection_cycle_consistency.py",
                            "--output",
                            str(root / label),
                            "--config",
                            str(calibrated),
                            "--warm-start",
                            "--devices",
                            str(gpu),
                        ],
                    )
                    audit = audit_cell(cell, root / label, read(calibrated))
                    write_json(root / (label + "-audit.json"), audit)
                    row = result_row(cell, root / label, audit)
                    with lock:
                        results[label] = row
                except Exception:  # noqa: BLE001 -- retain a failed cell and finish independent cells
                    with lock:
                        failures[label] = traceback.format_exc()
                        write_json(root / (label + "-failure.json"), {"traceback": failures[label]})
                with lock:
                    render_grid(root, cells, results, failures)
                    status(
                        root,
                        "running",
                        completed=list(results),
                        failures=list(failures),
                        total=len(cells),
                    )

        status(root, "running", completed=list(results), total=len(cells))
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker, gpu) for gpu in [0, 1]]
            for future in futures:
                future.result()
        verify()
        render_grid(root, cells, results, failures, final=True)
        costs = {
            k: sum(r["new_costs"][k] for r in results.values())
            for k in ["updates", "record_visits", "training_seconds", "supported_flops"]
        }
        write_json(
            root / "summary.json",
            {
                "rows": list(results.values()),
                "failures": failures,
                "costs_new_completed": costs,
                "reused_cells": [c["label"] for c in cells if "reuse" in c],
                "wall_seconds": time.perf_counter() - started,
                "scope": spec["scope"],
                "smoke": args.smoke,
                "all_cells_complete": len(results) == len(cells),
                "test_id_evaluated": False,
                "seed": 0,
            },
        )
        status(
            root,
            "complete" if not failures else "complete_with_failures",
            completed=list(results),
            failures=list(failures),
            total=len(cells),
            wall_seconds=time.perf_counter() - started,
        )
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
