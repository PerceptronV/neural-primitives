"""Runnable original-objective controls on our adapted benchmark architectures.

These controls reproduce objective structure, not the original datasets, model
hyperparameters, optimizer schedules or published numerical results.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.common.provenance import environment, module_hash, seed_for, write_json
from language_regularisation.models.symbolic import SymbolicConfig, make_consumer, make_producer
from language_regularisation.models.symbolic.nli.objectives import leave_one_out
from language_regularisation.training.acquisition import evaluate
from language_regularisation.training.core import (
    BatchSchedule,
    SymbolicAdapter,
    TrainConfig,
    concatenate_records,
)
from language_regularisation.training.regimes import unique_parameters

from .io import load_records, new_run, read_manifest


def original_loss(architecture, producer, consumer, batch, *, pad_id=0, reuse_weight=1e-5):
    if architecture == "nli":
        # This is training data: all examples in the group can act as induction
        # evidence, but each predicted example is excluded from its own producer input.
        x = torch.cat((batch["support_x"], batch["query_x"][:, None]), 1)
        y = torch.cat((batch["support_y"], batch["query_y"][:, None]), 1)
        return leave_one_out(producer, consumer, x, y, pad_id=pad_id, reuse_weight=reuse_weight)
    if architecture == "neo":
        # Original ungrouped observations use the training pair itself. At
        # validation, ordinary support-only induction and query replay are used.
        program = producer(batch["query_x"][:, None], batch["query_y"][:, None])
        return producer.auxiliary_loss(program, objective="ungrouped_reconstruction")
    raise ValueError("Unknown original-objective architecture")


def train_records(
    architecture,
    producer,
    consumer,
    fit,
    outer,
    val,
    settings,
    *,
    seed=0,
    selection_interval=128,
    reuse_weight=1e-5,
):
    if (fit.partition, outer.partition, val.partition) != (
        "train_fit",
        "train_outer_query",
        "val_id",
    ):
        raise ValueError("Original controls require training and ID-validation allocations")
    if selection_interval < 1 or reuse_weight < 0:
        raise ValueError("Invalid original-objective settings")
    pool = concatenate_records(fit, outer)
    adapter = SymbolicAdapter(producer.config.pad_id)
    parameters = unique_parameters(producer, consumer)
    cls = torch.optim.Adam if settings.optimiser == "adam" else torch.optim.SGD
    optimiser = cls(parameters, lr=settings.learning_rate)
    schedule = BatchSchedule(len(pool), settings.batch_size, seed_for("task-order", seed))
    best, score, trace, seen = None, float("-inf"), [], set()
    start = time.perf_counter()
    with FlopCounterMode(display=False) as counter:
        for step in range(settings.updates):
            indices = schedule.next()
            seen.update(pool.example_ids[int(i)] for i in indices)
            batch = pool.batch(indices, settings.device)
            producer.train()
            consumer.train()
            optimiser.zero_grad(set_to_none=True)
            loss = original_loss(
                architecture,
                producer,
                consumer,
                batch,
                pad_id=producer.config.pad_id,
                reuse_weight=reuse_weight,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite original-objective loss")
            loss.backward()
            if settings.gradient_clip:
                torch.nn.utils.clip_grad_norm_(
                    parameters, settings.gradient_clip, error_if_nonfinite=True
                )
            optimiser.step()
            if (step + 1) % selection_interval == 0 or step + 1 == settings.updates:
                metrics = evaluate(
                    producer, consumer, adapter, val, settings.query_batch_size, settings.device
                )
                trace.append(
                    {"update": step + 1, "objective_loss": float(loss.detach()), **metrics}
                )
                if metrics["exact_accuracy"] > score:
                    score = metrics["exact_accuracy"]
                    best = (
                        {k: v.detach().cpu().clone() for k, v in producer.state_dict().items()},
                        {k: v.detach().cpu().clone() for k, v in consumer.state_dict().items()},
                    )
    producer.load_state_dict(best[0])
    consumer.load_state_dict(best[1])
    return {
        "control": f"{architecture}-original-objective-on-adapted-benchmark",
        "selection": "resident val_id query exact accuracy",
        "trace": trace,
        "paper_reproduction": False,
        "channel": producer.config.channel,
        "objective": "leave-one-out likelihood plus token reuse"
        if architecture == "nli"
        else "ungrouped support reconstruction plus configured grounding and optional VQ losses",
        "nli_training_group": "provided supports plus one training query; every fold excludes its target"
        if architecture == "nli"
        else None,
        "reuse_weight": reuse_weight if architecture == "nli" else None,
        "grounding_weight": producer.config.grounding_weight if architecture == "neo" else None,
        "length_coefficient": producer.config.length_penalty if architecture == "neo" else None,
        "neo_quantizer": producer.config.neo_quantizer if architecture == "neo" else None,
        "neo_vq_commitment_weight": producer.config.neo_vq_commitment_weight
        if architecture == "neo"
        else None,
        "codebook_update": "optimiser parameters; no EMA"
        if producer.config.neo_quantizer == "normalized_vq"
        else None,
        "costs": {
            "updates": settings.updates,
            "execution_records_seen": settings.updates * settings.batch_size,
            "distinct_query_labels": len(seen),
            "flops": int(counter.get_total_flops()),
            "elapsed_seconds": time.perf_counter() - start,
            "flops_basis": "PyTorch supported operators including all leave-one-out folds, backward and selection",
        },
    }


def train(config, data_dir, output):
    out = new_run(output)
    start = time.perf_counter()
    try:
        architecture = config["architecture"]
        if architecture not in {"nli", "neo"}:
            raise ValueError("Original controls support NLI or NEO")
        manifest = read_manifest(data_dir)
        diagnostic = bool(config.get("diagnostic", False))
        if manifest["diagnostic"] and not diagnostic:
            raise ValueError("Diagnostic data cannot enter confirmatory runs")
        if config.get("episode_limit") is not None and not diagnostic:
            raise ValueError("Episode limits are diagnostic only")
        seed = int(config.get("seed", 0))
        torch.manual_seed(seed)
        model_cfg, settings = SymbolicConfig(**config["model"]), TrainConfig(**config["training"])
        producer = make_producer(architecture, model_cfg).to(settings.device)
        consumer = (
            producer.reference
            if architecture == "neo"
            else make_consumer(model_cfg).to(settings.device)
        )
        support_count = config.get("support_count", 3)
        fit, outer, val = [
            load_records(data_dir, partition, support_count, config.get("episode_limit"))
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
        record = train_records(
            architecture,
            producer,
            consumer,
            fit,
            outer,
            val,
            settings,
            seed=seed,
            selection_interval=config.get("selection_interval", 128),
            reuse_weight=config.get("reuse_weight", 1e-5),
        )
        checkpoint = {
            "format_version": 1,
            "architecture": architecture,
            "model_config": asdict(model_cfg),
            "producer": producer.state_dict(),
            "consumer": consumer.state_dict(),
            "reference_resident": architecture == "neo",
            "producer_hash": module_hash(producer),
            "config": config,
            "data_manifest_sha256": manifest_hash,
            "regime": "original-objective",
            "support_count": support_count,
            "seed": seed,
            "diagnostic": diagnostic,
            "selection": record["selection"],
            "environment": environment(),
            "paper_reproduction": False,
        }
        torch.save(checkpoint, out / "checkpoint.pt")
        write_json(out / "training.json", record)
        write_json(
            out / "complete.json",
            {
                "status": "complete",
                "producer_hash": checkpoint["producer_hash"],
                "diagnostic": diagnostic,
            },
        )
        return {
            "output": str(out),
            "producer_hash": checkpoint["producer_hash"],
            "diagnostic": diagnostic,
        }
    except Exception as exc:
        write_json(
            out / "failed.json",
            {
                "status": "failed",
                "error": repr(exc),
                "config": config,
                "elapsed_seconds": time.perf_counter() - start,
            },
        )
        raise
