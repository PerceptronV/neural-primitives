"""Immutable, two-GPU fresh ramped-cycle grid with paired multi-seed controls."""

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

from experiments.object_selection.cycle_experiment import fresh_models
from experiments.object_selection.data import digest
from experiments.object_selection.run import ROOT, sources, status
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.core import BatchSchedule

DATASET = Path("runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset")
SPEC = Path("configs/object_selection/fresh_ramped_contrastive_grid.json")
MODES = ["baseline", "expected"]


def read(path):
    return json.loads(Path(path).read_text())


def validate_spec(spec, recipe):
    expected = {(s, a) for s in [4, 8, 16, 32] for a in [2, 4, 8, 16, 32]} - {(4, 2)}
    expected |= {(32, 64), (3, 4)}
    keys = [(c["slots"], c["alphabet"]) for c in spec["cells"]]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Require the 21 declared architectures, excluding 4x2")
    if spec["seeds"] != [0, 1, 2] or spec["devices"] != [0, 1]:
        raise ValueError("This campaign declares three seeds 0/1/2 and GPUs 0/1")
    forbidden = {
        "parent",
        "reuse",
        "predecessor_checkpoint",
        "predecessor_recovery",
        "resume_from",
        "checkpoint",
    }
    for cell in spec["cells"]:
        if cell[
            "label"
        ] != f"slots{cell['slots']}_alphabet{cell['alphabet']}" or forbidden.intersection(cell):
            raise ValueError("Invalid label or inherited cell")
    if forbidden.intersection(recipe) or recipe.get("inherited_updates") != 0:
        raise ValueError("Every grid run must start from scratch")
    required = {
        "joint_updates": 24000,
        "cycle_schedule": "contrastive_linear_ramp",
        "cycle_ramp_updates": 24000,
        "cycle_initial_fraction": 0.01,
        "cycle_weight": 0.1,
        "cycle_objective": "contrastive",
        "cycle_gradient_clip_ratio": 0.5,
        "contrastive_temperature": 0.1,
    }
    if any(recipe.get(k) != v for k, v in required.items()):
        raise ValueError("Recipe differs from the declared paired ramp")


def job_config(recipe, cell, seed, smoke=False):
    cfg = json.loads(json.dumps(recipe))
    label = cell.get("cell_label", cell["label"])
    cfg.update(
        slots=cell["slots"],
        alphabet=cell["alphabet"],
        seed=seed,
        generator_seeds=[seed],
        condition_label=label,
        experiment=f"fresh-ramped-contrastive-{label}-seed{seed}",
    )
    if smoke:
        cfg.update(
            joint_updates=8,
            save_interval=4,
            diagnostic_interval=4,
            diagnostic_records=16,
            cycle_ramp_updates=8,
            selection="Fixed 8-update execution smoke; not a scientific result",
        )
        cfg["lr_schedule"]["warmup_updates"] = 2
    return cfg


def initial_identity(cfg):
    p, c = fresh_models(cfg, "cpu")
    return {
        "producer_hash": module_hash(p),
        "consumer_hash": module_hash(c),
        "order_seed": seed_for("task-order", cfg["seed"]),
    }


def audit_pair(root, cfg):
    """Independent fresh sampler/Adam/ramp/clipping and ordered-outcome audit."""
    request = read(root / "request.json")
    assert not request["warm_start"] and request["seed"] == cfg["seed"]
    assert request["config"] == cfg and read(root / "status.json")["stage"] == "complete"
    assert all(
        digest(root / "sources" / n) == h == digest(ROOT / n) for n, h in request["sources"].items()
    )
    verification = read(root / "comparison/verification.json")
    assert verification["passed"]
    report = read(root / "comparison/summary.json")
    assert report["seed"] == cfg["seed"]
    assert digest(root / "comparison/summary.json") == verification["comparison_sha256"]
    identity = initial_identity(cfg)
    total = cfg["joint_updates"]
    manifest = read(DATASET / "manifest.json")
    initial_ids = []
    for mode in MODES:
        parent = root / mode
        initial = read(parent / "initial-verification.json")
        assert all(initial[k] == v for k, v in identity.items())
        assert initial["initial_adam_age"] == initial["inherited_updates"] == 0
        initial_ids.append(initial["diagnostic_record_ids"])
        rec = torch.load(parent / "recovery.pt", map_location="cpu", weights_only=False)
        ck = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)
        assert ck["config"]["seed"] == rec["settings"]["seed"] == cfg["seed"]
        assert rec["total_update"] == rec["additional_update"] == total
        assert rec["inherited_costs"] == {"updates": 0}
        assert all(int(v["step"]) == total for v in rec["optimiser"]["state"].values())
        state = rec["schedule"]
        sampler = BatchSchedule(state["size"], state["batch_size"], identity["order_seed"])
        for _ in range(total):
            sampler.next()
        assert sampler.offset == state["offset"]
        assert torch.equal(sampler.order, state["order"])
        assert torch.equal(sampler.rng.get_state(), state["rng"])
        for part in ["producer", "consumer"]:
            assert all(
                torch.equal(v, rec[part][k]) and torch.isfinite(v).all()
                for k, v in ck[part].items()
            )
        assert digest(parent / "checkpoint.pt") == report["runs"][mode]["checkpoint_sha256"]
        for split in ["val_id", "test_ood"]:
            where = parent if split == "val_id" else root / "resident-ood" / mode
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
        assert read(root / "resident-ood" / mode / "report.json")["seed"] == cfg["seed"]
    assert initial_ids[0] == initial_ids[1]
    history = read(root / "expected/cycle-batch-history.json")
    assert len(history) == total
    clipped = {"encoder": 0, "decoder": 0}
    for step, row in enumerate(history, 1):
        weight = cfg["cycle_weight"] * (
            cfg["cycle_initial_fraction"]
            + (1 - cfg["cycle_initial_fraction"])
            * min(1, (step - 1) / (cfg["cycle_ramp_updates"] - 1))
        )
        assert row["additional_update"] == step
        assert math.isclose(row["cycle_weight"], weight, rel_tol=1e-12)
        assert row["contrastive_weight"] == row["cycle_weight"]
        assert math.isclose(
            row["auxiliary_loss"],
            row["expected_cycle_loss_mean_token"] + row["contrastive_loss"],
            rel_tol=3e-7,
        )
        assert math.isclose(
            row["weighted_cycle_loss"], weight * row["auxiliary_loss"], rel_tol=1e-12
        )
        for group, g in row["cycle_gradient_clipping"].items():
            assert all(math.isfinite(v) for v in g.values())
            limit = cfg["cycle_gradient_clip_ratio"] * g["task_gradient_l2"]
            before = g["weighted_cycle_gradient_l2_before_clip"]
            scale = g["cycle_gradient_scale"]
            after = g["weighted_cycle_gradient_l2_after_clip"]
            assert math.isclose(limit, g["cycle_gradient_limit_l2"], rel_tol=1e-12, abs_tol=1e-15)
            assert 0 <= scale <= 1 and after <= limit + 1e-12
            assert math.isclose(scale, min(1, limit / before) if before else 1, rel_tol=1e-12)
            assert math.isclose(after, before * scale, rel_tol=1e-12, abs_tol=1e-15)
            clipped[group] += int(scale < 1)
    audit = {
        "passed": True,
        "seed": cfg["seed"],
        "initial_identity": identity,
        "updates_per_branch": total,
        "all_adam_ages": total,
        "fresh_sampler_replayed": True,
        "all_ramp_weights_verified": True,
        "module_clip_bounds_checked": 2 * total,
        "clipped_updates": clipped,
        "full_ordered_trials_checked": True,
        "comparison_sha256": verification["comparison_sha256"],
    }
    write_json(root / "grid-audit.json", audit)
    result = {
        "slots": cfg["slots"],
        "alphabet": cfg["alphabet"],
        "seed": cfg["seed"],
        "root": str(root),
        "costs": report["costs"],
        "audit": audit,
    }
    for mode in MODES:
        result[mode] = {
            split: report["runs"][mode]["splits"][split] for split in ["val_id", "test_ood"]
        }
    return result


def aggregate_jobs(jobs, results, failures):
    cells = []
    for slots, alphabet in sorted({(j["slots"], j["alphabet"]) for j in jobs}):
        planned = [j for j in jobs if (j["slots"], j["alphabet"]) == (slots, alphabet)]
        completed = [results[j["label"]] for j in planned if j["label"] in results]
        row = {
            "slots": slots,
            "alphabet": alphabet,
            "planned_seeds": [j["seed"] for j in planned],
            "completed_seeds": [r["seed"] for r in completed],
            "failed_seeds": [j["seed"] for j in planned if j["label"] in failures],
            "complete": len(completed) == len(planned),
        }
        for mode in MODES:
            row[mode] = {}
            for split in ["val_id", "test_ood"]:
                values = [r[mode][split]["accuracy"] for r in completed]
                row[mode][split] = {
                    "mean": float(np.mean(values)) if values else None,
                    "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    "n": len(values),
                }
        delta = [
            100 * (r["expected"]["test_ood"]["accuracy"] - r["baseline"]["test_ood"]["accuracy"])
            for r in completed
        ]
        row["paired_ood_delta_pp"] = {
            "mean": float(np.mean(delta)) if delta else None,
            "sample_sd": float(np.std(delta, ddof=1)) if len(delta) > 1 else None,
        }
        cells.append(row)
    return cells


def render(root, jobs, results, failures, running, final=False):
    cells = aggregate_jobs(jobs, results, failures)
    payload = {
        "cells": cells,
        "results": results,
        "failures": failures,
        "running": running,
        "completed_pairs": len(results),
        "planned_pairs": len(jobs),
        "test_id_evaluated": False,
        "fixed_endpoint": True,
        "uncertainty": "Sample SD across training seeds, not pooled boards; partial cells marked",
    }
    write_json(root / "grid.json", payload)
    body = [
        "<!doctype html><meta charset='utf-8'><title>Fresh ramped cycle grid</title>",
        "<style>body{font:16px system-ui;margin:30px;color:#17243b}table{border-collapse:collapse;margin-bottom:24px}td,th{border:1px solid #ccd4df;padding:10px;text-align:center}small{display:block;color:#536174}.partial{background:#fff1cf}</style>",
        f"<h1>Fresh ramped cycle · {len(results)}/{len(jobs)} seed pairs complete</h1>",
        "<p>Both auxiliary weights ramp 0.001 → 0.1. Each model starts from scratch. Joint decoder; fixed endpoints. Each metric is mean ± sample SD across seeds (percentage points). Failed and incomplete cells remain visible.</p>",
    ]
    slots_set = sorted({j["slots"] for j in jobs})
    alphabets = [2, 4, 8, 16, 32, 64]
    for mode, title in [("baseline", "Task-only"), ("expected", "Ramped cycle + contrastive")]:
        body.append(
            f"<h2>{title}</h2><table><tr><th>Slots / alphabet</th>"
            + "".join(f"<th>{a}</th>" for a in alphabets)
            + "</tr>"
        )
        for slots in slots_set:
            body.append(f"<tr><th>{slots}</th>")
            for alphabet in alphabets:
                c = next(
                    (c for c in cells if (c["slots"], c["alphabet"]) == (slots, alphabet)), None
                )
                if c is None:
                    body.append(
                        "<td>" + ("Excluded" if (slots, alphabet) == (4, 2) else "—") + "</td>"
                    )
                    continue
                metrics = []
                for split, label in [("val_id", "ID"), ("test_ood", "OOD")]:
                    m = c[mode][split]
                    value = (
                        "Pending"
                        if m["mean"] is None
                        else f"{100 * m['mean']:.2f}"
                        + (f" ± {100 * m['sample_sd']:.2f}" if m["sample_sd"] is not None else "")
                    )
                    metrics.append(f"{label}: {value}")
                note = f"<small>{len(c['completed_seeds'])}/{len(c['planned_seeds'])} seeds; {len(c['failed_seeds'])} failed</small>"
                body.append(
                    f"<td class='{'' if c['complete'] else 'partial'}'>"
                    + "<br>".join(metrics)
                    + note
                    + "</td>"
                )
            body.append("</tr>")
        body.append("</table>")
    body.append(
        "<h2>Per-seed results</h2><table><tr><th>Slots × alphabet</th><th>Seed</th><th>Task ID / OOD</th><th>Auxiliary ID / OOD</th><th>OOD difference</th><th>Status</th></tr>"
    )
    for job in jobs:
        result = results.get(job["label"])
        values = []
        for mode in MODES:
            values.append(
                "—"
                if result is None
                else f"{100 * result[mode]['val_id']['accuracy']:.2f} / {100 * result[mode]['test_ood']['accuracy']:.2f}"
            )
        delta = (
            "—"
            if result is None
            else f"{100 * (result['expected']['test_ood']['accuracy'] - result['baseline']['test_ood']['accuracy']):+.2f} pp"
        )
        state = (
            "Complete"
            if result
            else "Failed; retained"
            if job["label"] in failures
            else "Running"
            if job["label"] in running
            else "Pending"
        )
        body.append(
            f"<tr><td>{job['slots']} × {job['alphabet']}</td><td>{job['seed']}</td><td>{values[0]}</td><td>{values[1]}</td><td>{delta}</td><td>{state}</td></tr>"
        )
    body.append("</table>")
    if failures:
        body.append("<pre>" + html.escape(json.dumps(failures, indent=2)) + "</pre>")
    temporary = root / "index.tmp"
    temporary.write_text("\n".join(body))
    temporary.replace(root / "index.html")
    if final and results:
        plt = use_headless()
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        exports = []
        for ax, mode in zip(axes, MODES):
            matrix = np.full((len(slots_set), len(alphabets)), np.nan)
            for c in cells:
                m = c[mode]["test_ood"]
                if m["mean"] is None:
                    continue
                i, j = slots_set.index(c["slots"]), alphabets.index(c["alphabet"])
                matrix[i, j] = 100 * m["mean"]
                ax.text(
                    j, i, f"{100 * m['mean']:.1f}\nn={m['n']}", ha="center", va="center", fontsize=9
                )
                exports.append(
                    {
                        "mode": mode,
                        "slots": c["slots"],
                        "alphabet": c["alphabet"],
                        "ood_mean": m["mean"],
                        "ood_sample_sd": m["sample_sd"],
                        "n": m["n"],
                        "complete": c["complete"],
                    }
                )
            ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues", alpha=0.45)
            ax.set_xticks(range(len(alphabets)), alphabets)
            ax.set_yticks(range(len(slots_set)), slots_set)
            ax.set_xlabel("Alphabet size")
            ax.set_ylabel("Slots")
            ax.set_title(mode)
        fig.tight_layout()
        save_figure(
            fig,
            root / "ood-grid.pdf",
            title="Fresh multi-seed ramped auxiliary comparison",
            data=exports,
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
    recipe = read(spec["recipe"])
    validate_spec(spec, recipe)
    assert digest(spec["recipe"]) == spec["recipe_sha256"]
    jobs = [
        {**c, "seed": seed, "cell_label": c["label"], "label": f"{c['label']}_seed{seed}"}
        for c in spec["cells"]
        for seed in spec["seeds"]
    ]
    if args.smoke:
        jobs = [
            j
            for j in jobs
            if (j["slots"], j["alphabet"], j["seed"])
            in {(3, 4, 1), (3, 4, 2), (8, 2, 2), (32, 64, 1)}
        ]
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    for name in ["logs", "configs"]:
        (root / name).mkdir()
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
        dest = root / "sources" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    configs = {}
    identities = {}
    for job in jobs:
        cfg = job_config(recipe, job, job["seed"], args.smoke)
        configs[job["label"]] = cfg
        write_json(root / "configs" / f"{job['label']}.json", cfg)
        job["config_sha256"] = digest(root / "configs" / f"{job['label']}.json")
        identities[job["label"]] = initial_identity(cfg)
    for key in ["producer_hash", "consumer_hash", "order_seed"]:
        for cell in spec["cells"]:
            values = [identities[j["label"]][key] for j in jobs if j["cell_label"] == cell["label"]]
            assert len(set(values)) == len(values), (
                f"Duplicate seed identity: {cell['label']} {key}"
            )
    datahash = digest(DATASET / "complete.json")
    write_json(
        root / "request.json",
        {
            "spec": spec,
            "jobs": jobs,
            "sources": hashes,
            "smoke": args.smoke,
            "dataset_complete_sha256": datahash,
            "devices": spec["devices"],
        },
    )
    write_json(
        root / "initialisation-audit.json",
        {"passed": True, "identities": identities, "no_inherited_state": True},
    )
    results, failures, running = {}, {}, {}
    lock = threading.Lock()
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)
    started = time.perf_counter()

    def verify():
        assert all(digest(ROOT / n) == h for n, h in hashes.items()), "Bound source changed"
        assert digest(DATASET / "complete.json") == datahash
        assert all(
            digest(root / "configs" / f"{j['label']}.json") == j["config_sha256"] for j in jobs
        )

    def publish(final=False):
        render(root, jobs, results, failures, running, final)
        status(
            root,
            ("complete_with_failures" if failures else "complete") if final else "running",
            completed_pairs=len(results),
            failed_pairs=len(failures),
            total_pairs=len(jobs),
            running=running,
            wall_seconds=time.perf_counter() - started,
        )

    def worker(gpu):
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            verify()  # A provenance failure stops this worker rather than consuming more jobs.
            label = job["label"]
            out = root / label
            with lock:
                running[label] = {"gpu": gpu}
                publish()
            try:
                command = [
                    sys.executable,
                    "scripts/run_selection_cycle_consistency.py",
                    "--output",
                    str(out),
                    "--config",
                    str(root / "configs" / f"{label}.json"),
                    "--devices",
                    str(gpu),
                ]
                with (root / "logs" / f"{label}.log").open("x") as log:
                    proc = subprocess.Popen(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=dict(
                            os.environ, PYTHONPATH=".", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
                        ),
                    )
                    write_json(
                        root / f"{label}-process.json",
                        {"pid": proc.pid, "command": command, "gpu": gpu},
                    )
                    with lock:
                        running[label]["pid"] = proc.pid
                        publish()
                    code = proc.wait()
                if code:
                    raise RuntimeError(f"Pair exited {code}; all artifacts retained")
                verify()
                with lock:
                    result = audit_pair(out, configs[label])
                    assert result["audit"]["initial_identity"] == identities[label]
                    results[label] = result
            except (RuntimeError, ValueError, AssertionError, OSError, KeyError):
                with lock:
                    failures[label] = {"traceback": traceback.format_exc(), "root": str(out)}
            finally:
                with lock:
                    running.pop(label, None)
                    publish()

    try:
        publish()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker, gpu) for gpu in spec["devices"]]
            for future in futures:
                future.result()
        verify()
        publish(final=True)
    except BaseException:
        status(
            root,
            "failed_or_interrupted",
            traceback=traceback.format_exc(),
            completed_pairs=len(results),
        )
        raise


if __name__ == "__main__":
    main()
