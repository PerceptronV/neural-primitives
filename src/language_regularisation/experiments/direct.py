"""Runnable raw-specification conditional training and support-only adaptation."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.common.provenance import environment, module_hash, seed_for, write_json
from language_regularisation.evaluation.test_time_training import AdaptationConfig, adapt_direct
from language_regularisation.models.symbolic import SymbolicConfig, make_direct_predictor
from language_regularisation.training.core import (
    BatchSchedule,
    SymbolicAdapter,
    TrainConfig,
    concatenate_records,
)

from .io import load_records, new_run, read_manifest


def evaluate_records(model, records, adapter, *, batch_size=64, device="cpu", adaptation=None):
    mode = model.training
    model.eval()
    rows, total_loss, total = [], 0.0, 0
    episode_matches, adaptation_costs = {}, []
    before = module_hash(model)
    try:
        for start in range(0, len(records), batch_size):
            batch = records.batch(slice(start, start + batch_size), device)
            if adaptation is None:
                with torch.no_grad():
                    prediction = model(batch["support_x"], batch["support_y"], batch["query_x"])
            else:
                # Flattened records may repeat an episode for separate queries.
                # Each record/fold is reset independently; the repeated compute is reported.
                seeds = [
                    seed_for("ttt-task", adaptation.seed, identifier)
                    for identifier in records.record_ids[start : start + len(batch["query_x"])]
                ]
                result = adapt_direct(
                    model,
                    batch["support_x"],
                    batch["support_y"],
                    batch["query_x"],
                    adaptation,
                    task_seeds=seeds,
                )
                prediction = result.predictions
                adaptation_costs.append(result.costs)
            correct = adapter.exact_matches(prediction, batch).tolist()
            n = len(correct)
            total_loss += float(adapter.loss(prediction, batch).detach()) * n
            total += n
            for identifier, ok in zip(records.record_ids[start : start + n], correct):
                episode = identifier.rsplit("::q", 1)[0]
                episode_matches[episode] = episode_matches.get(episode, True) and ok
                rows.append({"record_id": identifier, "exact": ok})
    finally:
        model.train(mode)
        if module_hash(model) != before:
            raise RuntimeError("Direct evaluation mutated its base model")
    return {
        "exact_accuracy": sum(row["exact"] for row in rows) / total,
        "all_query_accuracy": sum(episode_matches.values()) / len(episode_matches),
        "loss": total_loss / total,
        "records": rows,
        "adaptation_costs": adaptation_costs,
    }


def train_records(model, fit, outer, val, settings, *, seed=0, selection_interval=128):
    if (fit.partition, outer.partition, val.partition) != (
        "train_fit",
        "train_outer_query",
        "val_id",
    ):
        raise ValueError("Direct training requires the declared training/ID-validation allocations")
    if selection_interval < 1:
        raise ValueError("Positive selection interval required")
    pool = concatenate_records(fit, outer)
    adapter = SymbolicAdapter(model.config.pad_id)
    optimiser_cls = torch.optim.Adam if settings.optimiser == "adam" else torch.optim.SGD
    optimiser = optimiser_cls(model.parameters(), lr=settings.learning_rate)
    order = BatchSchedule(len(pool), settings.batch_size, seed_for("task-order", seed))
    best, best_score, trace, seen = None, float("-inf"), [], set()
    start = time.perf_counter()
    with FlopCounterMode(display=False) as counter:
        for step in range(settings.updates):
            indices = order.next()
            seen.update(pool.example_ids[int(i)] for i in indices)
            batch = pool.batch(indices, settings.device)
            model.train()
            optimiser.zero_grad(set_to_none=True)
            output = model(batch["support_x"], batch["support_y"], batch["query_x"])
            loss = adapter.loss(output, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite direct training loss")
            loss.backward()
            if settings.gradient_clip:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), settings.gradient_clip, error_if_nonfinite=True
                )
            optimiser.step()
            if (step + 1) % selection_interval == 0 or step + 1 == settings.updates:
                metrics = evaluate_records(
                    model,
                    val,
                    adapter,
                    batch_size=settings.query_batch_size,
                    device=settings.device,
                )
                trace.append(
                    {
                        "update": step + 1,
                        **{k: metrics[k] for k in ("exact_accuracy", "all_query_accuracy", "loss")},
                    }
                )
                if metrics["exact_accuracy"] > best_score:
                    best_score = metrics["exact_accuracy"]
                    best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    return {
        "baseline": "raw-specification conditional",
        "selection": "resident val_id exact accuracy",
        "trace": trace,
        "optimiser": settings.optimiser,
        "costs": {
            "updates": settings.updates,
            "examples_seen": settings.updates * settings.batch_size,
            "distinct_examples": len(seen),
            "flops": int(counter.get_total_flops()),
            "elapsed_seconds": time.perf_counter() - start,
            "flops_basis": "PyTorch supported operators including backward and validation",
        },
    }


def train(config, data_dir, output):
    out = new_run(output)
    started = time.perf_counter()
    try:
        manifest = read_manifest(data_dir)
        diagnostic = bool(config.get("diagnostic", False))
        if manifest["diagnostic"] and not diagnostic:
            raise ValueError("Diagnostic data cannot enter confirmatory runs")
        if config.get("episode_limit") is not None and not diagnostic:
            raise ValueError("Episode limits are diagnostic only")
        seed = int(config.get("seed", 0))
        torch.manual_seed(seed)
        model_config, settings = (
            SymbolicConfig(**config["model"]),
            TrainConfig(**config["training"]),
        )
        if model_config.neo_quantizer != "categorical":
            raise ValueError("Direct controls do not use NEO quantizers")
        model = make_direct_predictor(model_config).to(settings.device)
        support_count, limit = config.get("support_count", 1), config.get("episode_limit")
        manifest_hash = hashlib.sha256((Path(data_dir) / "manifest.json").read_bytes()).hexdigest()
        warm_start_provenance = None
        if config.get("warm_start"):
            warm_path = Path(config["warm_start"])
            previous = torch.load(warm_path, map_location=settings.device, weights_only=False)
            if previous.get("baseline") != "direct" or previous["model_config"] != asdict(
                model_config
            ):
                raise ValueError("Direct warm-start architecture mismatch")
            if previous.get("data_manifest_sha256") != manifest_hash:
                raise ValueError(
                    "Direct warm-start data manifest differs from the declared protocol"
                )
            if previous.get("diagnostic", True) and not diagnostic:
                raise ValueError(
                    "Direct warm-start diagnostic provenance cannot enter confirmatory training"
                )
            previous_support = previous.get(
                "support_count", previous.get("config", {}).get("support_count", 1)
            )
            if previous_support != support_count:
                raise ValueError(
                    "Direct warm-start support count differs from the declared evidence protocol"
                )
            model.load_state_dict(previous["model"])
            if module_hash(model) != previous.get("model_hash"):
                raise ValueError("Direct warm-start model hash mismatch")
            source_record = warm_path.parent / "training.json"
            if not source_record.exists():
                raise ValueError(
                    "Direct warm-start requires its training record for compute provenance"
                )
            source_training = json.loads(source_record.read_text())
            warm_start_provenance = {
                "checkpoint_sha256": hashlib.sha256(warm_path.read_bytes()).hexdigest(),
                "model_hash": previous["model_hash"],
                "data_manifest_sha256": manifest_hash,
                "diagnostic": previous["diagnostic"],
                "support_count": support_count,
                "source_training_record": str(source_record),
                "source_training_record_sha256": hashlib.sha256(
                    source_record.read_bytes()
                ).hexdigest(),
                "source_costs": source_training["costs"],
            }
        fit, outer, val = [
            load_records(data_dir, partition, support_count, limit)
            for partition in ("train_fit", "train_outer_query", "val_id")
        ]
        manifest_hash = hashlib.sha256((Path(data_dir) / "manifest.json").read_bytes()).hexdigest()
        write_json(
            out / "run.json",
            {
                "status": "running",
                "config": config,
                "environment": environment(),
                "data_manifest_sha256": manifest_hash,
            },
        )
        result = train_records(
            model,
            fit,
            outer,
            val,
            settings,
            seed=seed,
            selection_interval=config.get("selection_interval", 128),
        )
        if warm_start_provenance is not None:
            source_costs = warm_start_provenance["source_costs"]
            inherited = source_costs.get("flops_including_warm_start", source_costs["flops"])
            result["warm_start_provenance"] = warm_start_provenance
            result["costs"]["warm_start_flops"] = inherited
            result["costs"]["flops_including_warm_start"] = result["costs"]["flops"] + inherited
        checkpoint = {
            "format_version": 1,
            "baseline": "direct",
            "support_count": support_count,
            "warm_start_provenance": warm_start_provenance,
            "model": model.state_dict(),
            "model_config": asdict(model_config),
            "model_hash": module_hash(model),
            "config": config,
            "seed": seed,
            "diagnostic": diagnostic,
            "data_manifest_sha256": manifest_hash,
            "environment": environment(),
        }
        torch.save(checkpoint, out / "checkpoint.pt")
        write_json(out / "training.json", result)
        write_json(
            out / "complete.json",
            {
                "status": "complete",
                "model_hash": checkpoint["model_hash"],
                "diagnostic": diagnostic,
            },
        )
        return {
            "output": str(out),
            "model_hash": checkpoint["model_hash"],
            "diagnostic": diagnostic,
        }
    except Exception as exc:
        write_json(
            out / "failed.json",
            {
                "status": "failed",
                "error": repr(exc),
                "config": config,
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        raise


def evaluate(checkpoint, data_dir, output, config, *, final=False):
    out = new_run(output)
    try:
        device = config.get("device", "cpu")
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        manifest = read_manifest(data_dir)
        digest = hashlib.sha256((Path(data_dir) / "manifest.json").read_bytes()).hexdigest()
        if ckpt["data_manifest_sha256"] != digest:
            raise ValueError("Direct evaluation manifest differs from training data")
        if final and (manifest["diagnostic"] or ckpt["diagnostic"]):
            raise ValueError("Diagnostic runs are not confirmatory evidence")
        if final and config.get("episode_limit") is not None:
            raise ValueError("Final evaluation cannot truncate records")
        support_count = config.get(
            "support_count",
            ckpt.get("support_count", ckpt.get("config", {}).get("support_count", 1)),
        )
        if support_count != ckpt.get(
            "support_count", ckpt.get("config", {}).get("support_count", 1)
        ):
            raise ValueError("Direct evaluation support count differs from training")
        model_cfg = SymbolicConfig(**ckpt["model_config"])
        model = make_direct_predictor(model_cfg).to(device)
        model.load_state_dict(ckpt["model"])
        if module_hash(model) != ckpt["model_hash"]:
            raise ValueError("Direct checkpoint hash mismatch")
        partitions = ["test_id"] if final else ["val_id"]
        if final and "test_ood" in manifest["accepted_counts"]:
            partitions.append("test_ood")
        adaptation = AdaptationConfig(**config["adaptation"]) if "adaptation" in config else None
        result = {}
        for partition in partitions:
            records = load_records(data_dir, partition, support_count, config.get("episode_limit"))
            result[partition] = evaluate_records(
                model,
                records,
                SymbolicAdapter(model_cfg.pad_id),
                batch_size=config.get("batch_size", 64),
                device=device,
                adaptation=adaptation,
            )
        write_json(
            out / "evaluation.json",
            {
                "status": "complete",
                "final": final,
                "config": config,
                "baseline": "raw-specification conditional",
                "model_hash": ckpt["model_hash"],
                "data_manifest_sha256": digest,
                "metrics": result,
                "environment": environment(),
            },
        )
        return {"output": str(out), "final": final, "partitions": partitions}
    except Exception as exc:
        write_json(out / "failed.json", {"status": "failed", "error": repr(exc), "config": config})
        raise
