"""Bound frozen-generator acquisition, bidirectional information audit and selective edits."""

import argparse
import hashlib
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
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.object_selection.model import SelectionConsumer
from experiments.object_selection.run import producer
from experiments.object_selection.teachability import (
    build_evaluations,
    cached_logits,
    code_program,
    collision_report,
    fit_edits,
    image_lookup,
    rewrite,
)
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.acquisition import fresh_consumer
from language_regularisation.training.core import BatchSchedule

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def bind_sources(out):
    files = list((ROOT / "src/language_regularisation").rglob("*.py"))
    files += list((ROOT / "experiments/object_selection").glob("*.py"))
    files += [
        ROOT / "scripts/run_shape_teachability.py",
        ROOT / "scripts/report_shape_teachability.py",
    ]
    bindings = {}
    for p in files:
        rel = p.relative_to(ROOT)
        dest = out / "source" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        bindings[str(rel)] = digest(dest)
    return bindings


def check_original_resident(value, cfg):
    expected = cfg.get("expected_original_resident_id", 5810 / 5824)
    if not (np.isfinite(value) and np.isfinite(expected) and 0 <= expected <= 1):
        raise RuntimeError("Non-finite or invalid original resident replay target")
    if abs(value - expected) > 1e-10:
        raise RuntimeError("Original resident historical ID result failed replay")


def prepare(config, out):
    cfg = read(config)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    bindings = bind_sources(out)
    write_json(out / "status.json", {"stage": "preparing", "pid": os.getpid()})
    assert digest(Path(cfg["dataset"]) / "complete.json") == cfg["dataset_complete_sha256"]
    data = load(cfg["dataset"], final=True)
    bank = data["train_fit"].bank
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    pairs, edits = build_evaluations(manifest, cfg["protocol_seed"])
    write_json(out / "bidirectional.json", pairs)
    write_json(out / "edit-trials.json", edits)
    lookup = image_lookup(manifest)
    goals = sorted(
        {
            i
            for (split, role, _), ids in lookup.items()
            if split in ("train_fit", "val_id", "test_ood") and role == "goal"
            for i in ids
        }
    )
    assert all(not manifest["images"][i]["id"].startswith("test_id/") for i in goals)
    conditions = {}
    for label, spec in cfg["conditions"].items():
        assert digest(spec["checkpoint"]) == spec["sha256"]
        saved = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)
        assert saved["binding"]["dataset_complete_sha256"] == cfg["dataset_complete_sha256"]
        assert saved["config"]["slots"] == saved["config"]["alphabet"] == 4
        parent = Path(spec["checkpoint"]).parent
        historical_sources = saved["binding"]["sources"]
        for relative, expected in historical_sources.items():
            assert digest(parent / "sources" / relative) == expected
        p = producer("learned", saved["config"], 0, "cpu").eval()
        p.load_state_dict(saved["producer"])
        assert module_hash(p) == saved["producer_hash"]
        codes = np.full((len(bank), 4), -1, dtype=np.int64)
        with torch.inference_mode():
            for start in range(0, len(goals), 64):
                indices = goals[start : start + 64]
                z = p(bank[indices]).validate(hard=True)
                codes[indices] = z.values.argmax(-1).numpy()
            check = goals[:: max(1, len(goals) // 64)]
            assert np.array_equal(p(bank[check]).values.argmax(-1).numpy(), codes[check])
        assert module_hash(p) == saved["producer_hash"]
        np.save(out / f"{label}-codes.npy", codes)
        reports = {}
        for name, rows in [
            ("bidirectional", pairs),
            ("old_id", manifest["splits"]["val_id"]),
            ("old_ood", manifest["splits"]["test_ood"]),
        ]:
            report = collision_report(rows, codes)
            write_json(out / f"{label}-{name}-collisions.json", report)
            reports[name] = {k: v for k, v in report.items() if k != "witnesses"}
        rules = fit_edits(manifest, codes, cfg["protocol_seed"])
        for row in edits:
            assert list(row["context"]) not in rules[row["rule"]]["calibration_contexts"]
        write_json(out / f"{label}-edit-rules.json", rules)
        # Reproduce the historical resident's ID result for the original checkpoint.
        original_resident = None
        if saved["consumer"] is not None:
            c = SelectionConsumer("learned", 4, 4).eval()
            c.load_state_dict(saved["consumer"])
            assert module_hash(c) == saved["consumer_hash"]
            features = extract_features(c, bank, manifest["splits"]["val_id"], "cpu")
            pred, _ = evaluate_rows(c, features, manifest["splits"]["val_id"], codes, "cpu")
            original_resident = float(
                (pred == np.array([r["target"] for r in manifest["splits"]["val_id"]])).mean()
            )
        conditions[label] = {
            "producer_hash": saved["producer_hash"],
            "model_config": saved["config"],
            "historical_sources_verified": len(historical_sources),
            "collisions": reports,
            "historical_resident_id": original_resident,
        }
    check_original_resident(conditions["original"]["historical_resident_id"], cfg)
    artefacts = {
        p.name: digest(p) for p in out.iterdir() if p.is_file() and p.name != "status.json"
    }
    write_json(
        out / "prepared.json",
        {
            "conditions": conditions,
            "files": artefacts,
            "sources": bindings,
            "bidirectional_records": len(pairs),
            "edit_records": len(edits),
            "test_id_evaluated": False,
        },
    )
    write_json(out / "status.json", {"stage": "prepared", "pid": os.getpid()})


def check_binding(out):
    cfg = read(out / "config.json")
    expected = cfg.get("runtime_identity")
    if expected is not None:
        actual = {
            "python_prefix": sys.prefix,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "numpy_version": np.__version__,
        }
        mismatch = {
            key: {"expected": expected[key], "actual": value}
            for key, value in actual.items()
            if expected[key] != value
        }
        if mismatch:
            raise RuntimeError(f"Acquisition runtime mismatch: {mismatch}")
    prepared = read(out / "prepared.json")
    for rel, expected in prepared["sources"].items():
        assert digest(out / "source" / rel) == expected, rel
    for name, expected in prepared["files"].items():
        assert digest(out / name) == expected, name
    return prepared


@torch.inference_mode()
def extract_features(c, bank, rows, device):
    c.eval()
    ids = sorted({i for row in rows for i in row["candidates"]})
    features = torch.zeros((len(bank), 64), device=device)
    for start in range(0, len(ids), 128):
        indices = ids[start : start + 128]
        features[indices] = c.vision(bank[indices].to(device))
    return features


@torch.inference_mode()
def evaluate_rows(c, features, rows, codes, device, override=None):
    predicted, losses = [], []
    for start in range(0, len(rows), 512):
        batch = rows[start : start + 512]
        cand = torch.tensor([r["candidates"] for r in batch], device=device)
        z = codes[[r["goal"] for r in batch]] if override is None else override[start : start + 512]
        scores = cached_logits(c, features, cand, torch.as_tensor(z, device=device))
        target = torch.tensor([r["target"] for r in batch], device=device)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite evaluation logits")
        predicted.extend(scores.argmax(-1).cpu().tolist())
        losses.extend(F.cross_entropy(scores, target, reduction="none").cpu().tolist())
    return np.asarray(predicted), np.asarray(losses)


def counts(rows, pred, loss=None):
    target = np.array([r["target"] for r in rows])
    result = {
        "correct": int((pred == target).sum()),
        "records": len(rows),
        "accuracy": float((pred == target).mean()),
    }
    if loss is not None:
        result["nll"] = float(loss.mean())
    if "group" in rows[0]:
        result["groups"] = {}
        for g in sorted({r["group"] for r in rows}):
            ix = np.array([r["group"] == g for r in rows])
            result["groups"][g] = {
                "correct": int((pred[ix] == target[ix]).sum()),
                "records": int(ix.sum()),
                "accuracy": float((pred[ix] == target[ix]).mean()),
            }
    return result


def evaluate_edits(c, features, rows, codes, rules, manifest, device, out):
    source = codes[[r["goal"] for r in rows]]
    overrides = {
        "unchanged": source,
        "target_code": codes[[r["target_goal"] for r in rows]],
        "edited": np.stack(
            [rewrite(source[i : i + 1], rules[r["rule"]]["rule"])[0] for i, r in enumerate(rows)]
        ),
    }
    for j in range(10):
        overrides[f"random{j}"] = np.stack(
            [
                rewrite(source[i : i + 1], rules[r["rule"]]["random"][j])[0]
                for i, r in enumerate(rows)
            ]
        )
    all_factors = np.array([r["category"] for r in manifest["images"]])
    targets = np.array([r["factors"] for r in rows])
    changed_factor = np.array([r["factor"] for r in rows])
    reports, arrays = {}, {"target": np.array([r["target"] for r in rows])}
    for label, z in overrides.items():
        pred, loss = evaluate_rows(c, features, rows, codes, device, z)
        report = counts(rows, pred, loss)
        selected = all_factors[
            np.array([r["candidates"] for r in rows])[np.arange(len(rows)), pred]
        ]
        match = selected == targets
        intended = match[np.arange(len(rows)), changed_factor]
        match[np.arange(len(rows)), changed_factor] = True
        preserved = match.all(-1)
        report.update(
            intended_factor_accuracy=float(intended.mean()),
            other_factors_preserved=float(preserved.mean()),
        )
        report["by_factor"] = {}
        for f in range(3):
            ix = changed_factor == f
            report["by_factor"][str(f)] = {
                "exact": float((pred[ix] == arrays["target"][ix]).mean()),
                "intended": float(intended[ix].mean()),
                "preserved": float(preserved[ix].mean()),
                "records": int(ix.sum()),
            }
        reports[label] = report
        arrays[label + "_predicted"] = pred
        arrays[label + "_codes"] = z
        arrays[label + "_intended"] = intended
        arrays[label + "_preserved"] = preserved
    np.savez_compressed(out / "edit-predictions.npz", **arrays)
    write_json(out / "edit-summary.json", reports)
    return reports


def worker(out, label, seed, device, preflight=False):
    prepared = check_binding(out)
    cfg = read(out / "config.json")
    assert seed in cfg["consumer_seeds"] and label in cfg["conditions"]
    destination = out / ("preflight" if preflight else "learners") / f"{label}-{seed}"
    destination.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def status(stage, **kw):
        write_json(
            destination / "status.json",
            dict(
                stage=stage,
                pid=os.getpid(),
                condition=label,
                seed=seed,
                elapsed_seconds=time.perf_counter() - started,
                **kw,
            ),
        )

    try:
        status("loading")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(0.20, device)
            torch.cuda.reset_peak_memory_stats(device)
        assert digest(Path(cfg["dataset"]) / "complete.json") == cfg["dataset_complete_sha256"]
        data = load(cfg["dataset"], device, final=True)
        bank = data["train_fit"].bank
        manifest = read(Path(cfg["dataset"]) / "manifest.json")
        codes = np.load(out / f"{label}-codes.npy")
        code_tensor = torch.as_tensor(codes, device=device)
        actual_seed = seed_for("shape-teachability-consumer", seed)
        c = fresh_consumer(lambda: SelectionConsumer("learned", 4, 4), actual_seed, device)
        initial_hash = module_hash(c)
        optimiser = torch.optim.Adam(c.parameters(), lr=cfg["learning_rate"])
        schedule = BatchSchedule(
            len(data["train_fit"]), cfg["batch_size"], seed_for("shape-teachability-order", seed)
        )
        pairs, edits = read(out / "bidirectional.json"), read(out / "edit-trials.json")
        rules = read(out / f"{label}-edit-rules.json")
        query = {
            "old_id": manifest["splits"]["val_id"],
            "old_ood": manifest["splits"]["test_ood"],
            "bidirectional": pairs,
        }
        budget = 8 if preflight else cfg["updates"]
        ages = [0, 8] if preflight else cfg["checkpoints"]
        order_hash = hashlib.sha256()
        curve = []
        write_json(
            destination / "request.json",
            {
                "condition": label,
                "seed": seed,
                "actual_seed": actual_seed,
                "initial_consumer_hash": initial_hash,
                "producer_hash": prepared["conditions"][label]["producer_hash"],
                "updates": budget,
                "preflight": preflight,
                "batch_size": cfg["batch_size"],
                "source_binding": digest(out / "prepared.json"),
            },
        )
        check_rows = pairs[:: max(1, len(pairs) // 16)][:16]
        for step in range(budget + 1):
            if step in ages:
                before = module_hash(c)
                features = extract_features(
                    c, bank, pairs + edits + query["old_id"] + query["old_ood"], device
                )
                with torch.inference_mode():
                    cand = torch.tensor([r["candidates"] for r in check_rows], device=device)
                    z = code_tensor[[r["goal"] for r in check_rows]]
                    direct = c(bank[cand], code_program(z))
                    cached = cached_logits(c, features, cand, z)
                    torch.testing.assert_close(direct, cached, atol=2e-5, rtol=2e-5)
                    if not torch.equal(direct.argmax(-1), cached.argmax(-1)):
                        raise RuntimeError("Feature cache changed selected candidate")
                record = {"updates": step, "examples_seen": step * cfg["batch_size"]}
                arrays = {}
                for name, rows in query.items():
                    pred, loss = evaluate_rows(c, features, rows, codes, device)
                    record[name] = counts(rows, pred, loss)
                    arrays[name + "_predicted"] = pred
                    arrays[name + "_target"] = np.array([r["target"] for r in rows])
                    arrays[name + "_nll"] = loss
                assert module_hash(c) == before
                np.savez_compressed(destination / f"predictions-{step}.npz", **arrays)
                curve.append(record)
                write_json(destination / "curve.json", curve)
                state = {
                    "consumer": c.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "schedule": {
                        "order": schedule.order,
                        "offset": schedule.offset,
                        "rng": schedule.rng.get_state(),
                        "size": schedule.size,
                        "batch_size": schedule.batch_size,
                    },
                    "updates": step,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None,
                    "producer_hash": prepared["conditions"][label]["producer_hash"],
                    "consumer_hash": before,
                    "initial_hash": initial_hash,
                    "order_sha256": order_hash.hexdigest(),
                }
                torch.save(state, destination / f"checkpoint-{step}.pt")
                status("training", updates=step, budget=budget, metrics=record)
                if step == budget:
                    evaluate_edits(c, features, edits, codes, rules, manifest, device, destination)
                del features
            if step == budget:
                break
            indices = schedule.next()
            order_hash.update(indices.numpy().tobytes())
            fit = data["train_fit"]
            indices_device = indices.to(bank.device)
            goal_ids = fit.goal[indices_device]
            candidates = bank[fit.candidates[indices_device]]
            target = fit.target[indices_device]
            z = code_tensor[goal_ids]
            if z.min() < 0:
                raise RuntimeError("Missing frozen fit code")
            c.train()
            optimiser.zero_grad(set_to_none=True)
            loss = F.cross_entropy(c(candidates, code_program(z)), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                c.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
            )
            optimiser.step()
            if (step + 1) % 128 == 0:
                status(
                    "training",
                    updates=step + 1,
                    budget=budget,
                    loss=float(loss),
                    gradient_norm=float(norm),
                )
        assert {int(v["step"]) for v in optimiser.state.values()} == {budget}
        assert digest(cfg["conditions"][label]["checkpoint"]) == cfg["conditions"][label]["sha256"]
        check_binding(out)
        write_json(
            destination / "summary.json",
            {
                "condition": label,
                "seed": seed,
                "updates": budget,
                "initial_consumer_hash": initial_hash,
                "final_consumer_hash": module_hash(c),
                "order_sha256": order_hash.hexdigest(),
                "final": curve[-1],
                "curve": curve,
                "elapsed_seconds": time.perf_counter() - started,
                "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20
                if device.startswith("cuda")
                else None,
                "generator_unchanged": True,
                "new_consumer_and_optimiser": True,
                "test_id_evaluated": False,
            },
        )
        status("complete", updates=budget)
    except BaseException as exc:
        status("failed", error=repr(exc), traceback=traceback.format_exc())
        raise


def supervise(out, device):
    check_binding(out)
    cfg = read(out / "config.json")
    write_json(out / "campaign-status.json", {"stage": "running", "pid": os.getpid()})
    try:
        for seed in cfg["consumer_seeds"]:
            for label in ("original", "meta32", "meta128"):
                destination = out / "learners" / f"{label}-{seed}"
                if destination.exists():
                    raise RuntimeError(f"Refusing implicit restart: {destination}")
                logpath = out / f"{label}-{seed}.log"
                with logpath.open("w") as log:
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            __file__,
                            "worker",
                            "--output",
                            str(out),
                            "--condition",
                            label,
                            "--seed",
                            str(seed),
                            "--device",
                            device,
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    write_json(
                        out / "campaign-status.json",
                        {
                            "stage": "running",
                            "pid": os.getpid(),
                            "worker_pid": proc.pid,
                            "condition": label,
                            "seed": seed,
                        },
                    )
                    code = proc.wait()
                if code != 0:
                    raise RuntimeError(f"Worker failed: {label} {seed}, exit {code}; see {logpath}")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("report_shape_teachability.py")),
                "--output",
                str(out),
            ],
            check=True,
        )
        write_json(out / "campaign-status.json", {"stage": "complete", "pid": os.getpid()})
    except BaseException as exc:
        write_json(
            out / "campaign-status.json",
            {
                "stage": "failed",
                "pid": os.getpid(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("mode", choices=["prepare", "worker", "supervise"])
    ap.add_argument("--config", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--condition")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2 if args.mode == "prepare" else 1)
    out = args.output.resolve()
    if args.mode == "prepare":
        prepare(args.config, out)
    elif args.mode == "worker":
        worker(out, args.condition, args.seed, args.device, args.preflight)
    else:
        supervise(out, args.device)


if __name__ == "__main__":
    main()
