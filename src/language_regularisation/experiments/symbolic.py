"""Executable symbolic training and acquisition, separated from dataset generation."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from language_regularisation.common.provenance import environment, module_hash, seed_for, write_json
from language_regularisation.models.symbolic import SymbolicConfig, make_consumer, make_producer
from language_regularisation.training.acquisition import acquire, evaluate
from language_regularisation.training.core import SymbolicAdapter, TrainConfig
from language_regularisation.training.costs import training_costs
from language_regularisation.training.regimes import acquisition_training, ordinary_training

from .io import load_records, new_run, read_manifest


def _train_impl(config, data_dir, output):
    out = new_run(output)
    manifest = read_manifest(data_dir)
    manifest_hash = hashlib.sha256((Path(data_dir) / "manifest.json").read_bytes()).hexdigest()
    diagnostic = bool(config.get("diagnostic", False))
    if manifest["diagnostic"] and not diagnostic:
        raise ValueError("Diagnostic datasets cannot enter confirmatory runs")
    seed = int(config.get("seed", 0))
    torch.manual_seed(seed)
    model_config = SymbolicConfig(**config["model"])
    if getattr(model_config, "neo_quantizer", "categorical") != "categorical":
        raise ValueError("Normalised VQ belongs to the separately labelled train-original control")
    training_config = TrainConfig(**config["training"])
    architecture = config["architecture"]
    regime = config["regime"]
    support_count = config.get("support_count", 1)
    objective = config.get("objective", "task_only")
    if objective == "task_only" and model_config.grounding_weight:
        raise ValueError(
            "Nonzero grounding requires the explicitly labelled grouped_with_grounding objective"
        )
    if objective == "grouped_with_grounding" and architecture != "neo":
        raise ValueError("State grounding requires the NEO reference system")
    # Both branches of a warm-start reset comparison separate the query executor
    # from the reference used for induction, while preserving their initial values.
    separate_reference = bool(
        config.get("separate_reference", regime == "reset" or bool(config.get("warm_start")))
    )
    if architecture == "neo" and regime == "reset" and not separate_reference:
        raise ValueError("NEO reset requires a separate reference and query consumer")
    factory = lambda: make_consumer(model_config)
    producer = make_producer(architecture, model_config).to(training_config.device)
    consumer = (
        producer.reference
        if architecture == "neo"
        and regime == "joint"
        and model_config.consumer_mode == "workspace"
        and not separate_reference
        else factory().to(training_config.device)
    )
    warm_start_provenance = None
    if config.get("warm_start"):
        warm_path = Path(config["warm_start"])
        checkpoint = torch.load(warm_path, map_location=training_config.device, weights_only=False)
        if checkpoint["architecture"] != architecture or checkpoint["model_config"] != asdict(
            model_config
        ):
            raise ValueError("Warm-start architecture mismatch")
        if checkpoint.get("data_manifest_sha256") != manifest_hash:
            raise ValueError(
                "Warm-start data manifest differs; cross-split transfer requires a separate protocol"
            )
        if checkpoint.get("diagnostic", True) and not diagnostic:
            raise ValueError("Warm-start diagnostic provenance cannot enter confirmatory training")
        previous_support = checkpoint.get(
            "support_count", checkpoint.get("config", {}).get("support_count", 1)
        )
        if previous_support != support_count:
            raise ValueError("Warm-start support count differs from the declared evidence protocol")
        if consumer is getattr(producer, "reference", None) and not checkpoint.get(
            "reference_resident", False
        ):
            raise ValueError(
                "A separated warm-start consumer cannot overwrite the producer reference"
            )
        producer.load_state_dict(checkpoint["producer"])
        if module_hash(producer) != checkpoint["producer_hash"]:
            raise ValueError("Warm-start producer hash mismatch")
        if checkpoint.get("consumer") is not None:
            consumer.load_state_dict(checkpoint["consumer"])
        elif regime in {"joint", "reset"}:
            raise ValueError(
                "Task continuation requires a resident consumer in its warm-start checkpoint"
            )
        source_record = warm_path.parent / "training.json"
        if not source_record.is_file():
            raise ValueError("Warm start requires its source training cost record")
        source_costs = training_costs(json.loads(source_record.read_text()))
        warm_start_provenance = {
            "checkpoint_sha256": hashlib.sha256(warm_path.read_bytes()).hexdigest(),
            "source_costs": source_costs,
            "producer_hash": checkpoint["producer_hash"],
            "data_manifest_sha256": manifest_hash,
            "regime": checkpoint.get("regime"),
            "diagnostic": checkpoint.get("diagnostic"),
            "source_training_record": str(warm_path.parent / "training.json"),
            "source_training_record_sha256": hashlib.sha256(
                (warm_path.parent / "training.json").read_bytes()
            ).hexdigest()
            if (warm_path.parent / "training.json").exists()
            else None,
            "separate_reference": separate_reference,
            "support_count": support_count,
        }
    limit = config.get("episode_limit")
    if limit is not None and not diagnostic:
        raise ValueError("Episode limits are diagnostic only")
    fit = load_records(data_dir, "train_fit", support_count, limit)
    outer = load_records(data_dir, "train_outer_query", support_count, limit)
    val = load_records(data_dir, "val_id", support_count, limit)
    adapter = SymbolicAdapter(model_config.pad_id, objective=objective)
    write_json(
        out / "run.json",
        {
            "config": config,
            "data_manifest": manifest,
            "environment": environment(),
            "status": "running",
        },
    )
    best = None
    best_score = float("-inf")
    selection = []
    start = time.perf_counter()
    try:
        if regime in {"joint", "reset"}:
            snapshot_enabled = config.get(
                "snapshot_acquisition", regime == "reset" or bool(config.get("warm_start"))
            )
            snapshot_settings = replace(
                training_config, updates=max(1, max(training_config.checkpoints))
            )
            if config.get("snapshot_training"):
                snapshot_settings = replace(snapshot_settings, **config["snapshot_training"])
            snapshot_learners = int(config.get("snapshot_learners", 2))
            if snapshot_enabled and snapshot_learners < 2:
                raise ValueError(
                    "Reset diagnostics require at least two independent snapshot learners"
                )

            def snapshot(update, current):
                directory = out / "snapshots" / f"update-{update:08d}"
                directory.mkdir(parents=True, exist_ok=False)
                digest = module_hash(current)
                torch.save(
                    {
                        "format_version": 1,
                        "architecture": architecture,
                        "model_config": asdict(model_config),
                        "producer": current.state_dict(),
                        "consumer": None,
                        "reference_resident": False,
                        "producer_hash": digest,
                        "config": config,
                        "data_manifest_sha256": manifest_hash,
                        "regime": regime,
                        "seed": seed,
                        "diagnostic": diagnostic,
                        "snapshot_update": update,
                        "support_count": support_count,
                        "snapshot_use": "development diagnostic only",
                    },
                    directory / "checkpoint.pt",
                )
                replicates = []
                costs = {
                    "flops": 0,
                    "elapsed_seconds": 0.0,
                    "consumer_updates": 0,
                    "examples_seen": 0,
                }
                for i in range(snapshot_learners):
                    learner_seed = seed_for("reset-snapshot-consumer", i)
                    result = acquire(
                        current, factory, adapter, fit, val, snapshot_settings, seed=learner_seed
                    )
                    replicates.append(
                        {"learner_seed": learner_seed, "curve": result.curve, "costs": result.costs}
                    )
                    for key in costs:
                        costs[key] += result.costs.get(key, 0)
                report = {
                    "replicates": replicates,
                    "costs": costs,
                    "producer_snapshot": str(directory / "checkpoint.pt"),
                    "training": asdict(snapshot_settings),
                    "selection_use": False,
                }
                write_json(directory / "acquisition.json", report)
                return report

            consumer, record = ordinary_training(
                producer,
                consumer,
                factory,
                adapter,
                fit,
                outer,
                val,
                training_config,
                regime=regime,
                seed=seed,
                reset_period=config.get("reset_period", 128),
                probe=val.batch(slice(0, min(16, len(val))), training_config.device),
                probe_task_ids=val.task_ids[: min(16, len(val))],
                selection_interval=config.get("selection_interval", 128),
                snapshot_interval=config.get("snapshot_interval"),
                snapshot_callback=snapshot if snapshot_enabled else None,
            )
        elif regime == "acquisition":
            interval = config.get("selection_interval", 100)
            iterations = config.get("outer_iterations", 2000)
            learners = config.get("outer_learners", 4)
            development_seeds = tuple(
                seed_for("development-consumer", i)
                for i in range(config.get("development_learners", 4))
            )

            def select(iteration, producer, record):
                nonlocal best, best_score
                if (iteration + 1) % interval and iteration + 1 != iterations:
                    return
                scores = []
                costs = {
                    "flops": 0,
                    "elapsed_seconds": 0.0,
                    "consumer_updates": 0,
                    "examples_seen": 0,
                }
                for learner_seed in development_seeds:
                    result = acquire(
                        producer, factory, adapter, fit, val, training_config, seed=learner_seed
                    )
                    scores.extend(row["exact_accuracy"] for row in result.curve)
                    for key in costs:
                        costs[key] += result.costs.get(key, 0)
                score = sum(scores) / len(scores)
                selection.append(
                    {
                        "iteration": iteration + 1,
                        "development_mean_exact_accuracy": score,
                        "learner_seeds": development_seeds,
                        "costs": costs,
                    }
                )
                if score > best_score:
                    best_score = score
                    best = {k: v.detach().cpu().clone() for k, v in producer.state_dict().items()}
                write_json(
                    out / "progress.json",
                    {"iteration": iteration + 1, "selection": selection, "last_outer": record},
                )
                return {
                    "costs": costs,
                    "development_mean_exact_accuracy": score,
                    "learner_seeds": development_seeds,
                }

            record = acquisition_training(
                producer,
                factory,
                adapter,
                fit,
                outer,
                training_config,
                iterations=iterations,
                learners=learners,
                seed=seed,
                producer_lr=config.get("producer_lr", 2e-4),
                callback=select,
                outer_query_records=config.get("outer_query_records", 128),
            )
            producer.load_state_dict(best)
            consumer = None
        else:
            raise ValueError("Regime must be joint, reset or acquisition")
        checkpoint = {
            "format_version": 1,
            "architecture": architecture,
            "model_config": asdict(model_config),
            "producer": producer.state_dict(),
            "consumer": consumer.state_dict() if consumer else None,
            "reference_resident": consumer is getattr(producer, "reference", None)
            and consumer is not None,
            "producer_hash": module_hash(producer),
            "consumer_hash": module_hash(consumer) if consumer is not None else None,
            "config": config,
            "data_manifest_sha256": manifest_hash,
            "regime": regime,
            "seed": seed,
            "diagnostic": diagnostic,
            "selection": selection,
            "warm_start": config.get("warm_start"),
            "warm_start_provenance": warm_start_provenance,
            "separate_reference": separate_reference,
            "support_count": support_count,
            "environment": environment(),
        }
        torch.save(checkpoint, out / "checkpoint.pt")
        costs = training_costs(record)
        inherited = warm_start_provenance["source_costs"] if warm_start_provenance else {}
        costs["warm_start_flops"] = inherited.get(
            "flops_including_warm_start", inherited.get("flops", 0)
        )
        costs["flops_including_warm_start"] = costs["flops"] + costs["warm_start_flops"]
        write_json(
            out / "training.json",
            {
                "record": record,
                "selection": selection,
                "costs": costs,
                "elapsed_seconds": time.perf_counter() - start,
                "diagnostic": diagnostic,
                "resident_exists": consumer is not None,
            },
        )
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
                "elapsed_seconds": time.perf_counter() - start,
            },
        )
        raise


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = SymbolicConfig(**ckpt["model_config"])
    producer = make_producer(ckpt["architecture"], cfg).to(device)
    producer.load_state_dict(ckpt["producer"])
    producer.eval()
    if module_hash(producer) != ckpt["producer_hash"]:
        raise ValueError("Checkpoint producer hash mismatch")
    return ckpt, cfg, producer


def acquisition_evaluation(checkpoint, data_dir, output, config, *, final=False):
    out = new_run(output)
    cfg = TrainConfig(**config["training"])
    ckpt, model, producer = load_checkpoint(checkpoint, cfg.device)
    if final and ckpt["diagnostic"]:
        raise ValueError("Diagnostic checkpoints are not confirmatory evidence")
    manifest = read_manifest(data_dir)
    manifest_hash = (
        __import__("hashlib").sha256((Path(data_dir) / "manifest.json").read_bytes()).hexdigest()
    )
    if manifest_hash != ckpt["data_manifest_sha256"]:
        raise ValueError(
            "Evaluation dataset manifest differs from the training checkpoint; transfer requires a separately declared protocol"
        )
    if final and manifest["diagnostic"]:
        raise ValueError("Diagnostic data cannot be final evidence")
    support_count = config.get("support_count", 1)
    limit = config.get("episode_limit")
    if limit and final:
        raise ValueError("Final evaluation cannot truncate test data")
    fit = load_records(data_dir, "train_fit", support_count, limit)
    partition = "test_id" if final else "val_id"
    query = load_records(data_dir, partition, support_count, limit)
    extra = {}
    if final and "test_ood" in manifest["accepted_counts"]:
        extra["ood"] = load_records(data_dir, "test_ood", support_count)
    seeds = config.get(
        "learner_seeds",
        [
            seed_for("final-consumer" if final else "development-consumer", i)
            for i in range(10 if final else 2)
        ],
    )
    if len(set(seeds)) != len(seeds):
        raise ValueError("Learner seeds must be distinct")
    forbidden = {
        seed_for("outer-learner", ckpt["seed"], t, i)
        for t in range(ckpt["config"].get("outer_iterations", 0))
        for i in range(ckpt["config"].get("outer_learners", 4))
    }
    if final:
        forbidden.update(
            seed_for("development-consumer", i)
            for i in range(ckpt["config"].get("development_learners", 4))
        )
        forbidden.update(
            seed_for("reset-snapshot-consumer", i)
            for i in range(ckpt["config"].get("snapshot_learners", 2))
        )
        if set(seeds) & forbidden:
            raise ValueError("Final consumers overlap training/development seeds")
    overrides = config.get("consumer_overrides", {})
    if set(overrides) - {
        "width",
        "heads",
        "feedforward",
        "encoder_layers",
        "executor_layers",
        "consumer_mode",
    }:
        raise ValueError(
            "Consumer transfer may change architecture, not the frozen interface alphabet or observations"
        )
    consumer_model = replace(model, **overrides)
    factory = lambda: make_consumer(consumer_model)
    adapter = SymbolicAdapter(model.pad_id)
    inheritance = config.get("inheritance", "none")
    inheritance_provenance = None
    if inheritance == "reference_io_embeddings":
        from language_regularisation.models.symbolic.inheritance import (
            make_reference_io_consumer_factory,
        )

        factory = make_reference_io_consumer_factory(producer, consumer_model)
        inheritance_provenance = factory.provenance
    elif inheritance != "none":
        raise ValueError("Unknown representation-inheritance condition")
    records = []
    for seed in seeds:
        result = acquire(
            producer, factory, adapter, fit, query, cfg, seed=seed, extra_queries=extra
        )
        record = {
            "generator_seed": ckpt["seed"],
            "learner_seed": seed,
            "curve": result.curve,
            "costs": result.costs,
            "producer_hash": result.producer_hash,
            "regime": ckpt["regime"],
            "partition": partition,
            "consumer_overrides": overrides,
            "inheritance": inheritance,
            "inheritance_provenance": inheritance_provenance,
        }
        if config.get("sample_budgets"):
            from language_regularisation.training.sample_efficiency import nested_acquisition

            record["sample_efficiency"] = nested_acquisition(
                producer,
                factory,
                adapter,
                fit,
                query,
                cfg,
                seed=seed,
                budgets=tuple(config["sample_budgets"]),
                passes=config.get("sample_passes", 10),
                extra_queries=extra,
            )
        write_json(out / f"learner-{seed}.json", record)
        records.append(record)
        if config.get("save_consumers", True):
            torch.save(
                {
                    "kind": "symbolic_consumer",
                    "consumer": result.consumer.state_dict(),
                    "consumer_hash": module_hash(result.consumer),
                    "model_config": asdict(consumer_model),
                    "producer_hash": result.producer_hash,
                    "learner_seed": seed,
                    "updates": cfg.updates,
                    "data_manifest_sha256": manifest_hash,
                    "diagnostic": ckpt["diagnostic"],
                },
                out / f"consumer-{seed}.pt",
            )
    resident = None
    if ckpt["consumer"] is not None:
        consumer = (
            producer.reference
            if ckpt.get("reference_resident")
            else make_consumer(model).to(cfg.device)
        )
        consumer.load_state_dict(ckpt["consumer"])
        resident = evaluate(producer, consumer, adapter, query, cfg.query_batch_size, cfg.device)
        for name, data in extra.items():
            resident.update(
                {
                    name + "_" + k: v
                    for k, v in evaluate(
                        producer, consumer, adapter, data, cfg.query_batch_size, cfg.device
                    ).items()
                }
            )
    summary = {
        "status": "complete",
        "final": final,
        "diagnostic": ckpt["diagnostic"],
        "resident": resident,
        "producer_hash": ckpt["producer_hash"],
        "replicates": records,
        "environment": environment(),
        "config": config,
    }
    write_json(out / "acquisition.json", summary)
    return {"output": str(out), "consumers": len(records), "resident": resident, "final": final}


def train(config, data_dir, output):
    try:
        return _train_impl(config, data_dir, output)
    except Exception as exc:
        path = Path(output)
        if path.exists() and not (path / "complete.json").exists():
            write_json(
                path / "failed.json", {"status": "failed", "error": repr(exc), "config": config}
            )
        raise
