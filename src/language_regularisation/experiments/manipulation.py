"""Goal-conditioned ACT uses the shared acquisition and reset procedures."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch

from language_regularisation.common.provenance import environment, module_hash, seed_for, write_json
from language_regularisation.models.manipulation.factory import build_manipulation_pair
from language_regularisation.training.acquisition import acquire
from language_regularisation.training.core import TrainConfig
from language_regularisation.training.costs import training_costs
from language_regularisation.training.regimes import acquisition_training, ordinary_training

from .io import new_run
from .manipulation_data import (
    PrivilegedOracleRecords,
    collection_sha256,
    load_corpora,
    verify_collection,
)


def _corpora(
    config, training_directory, validation_directory, representation=None, *, evaluate=False
):
    settings = TrainConfig(**config["training"])
    fit, outer, val, norm = load_corpora(
        training_directory,
        validation_directory,
        horizon=config.get("model", {}).get("horizon", 20),
        split_seed=config.get("split_seed", 4101),
        episode_cache_bytes=config.get("episode_cache_bytes", 0),
    )
    scene_hash = verify_collection(training_directory, "train")["scene_manifest_sha256"]
    pair = build_manipulation_pair(
        {**config, **({"regime": "evaluation"} if evaluate else {})},
        representation_checkpoint=representation,
        device=settings.device,
        expected_scene_manifest_sha256=scene_hash,
        expected_training_manifest_sha256=hashlib.sha256(
            (Path(training_directory) / "manifest.json").read_bytes()
        ).hexdigest(),
        expected_training_families=norm.training_families,
        expected_split_seed=config.get("split_seed", 4101),
    )
    if pair.representation is not None:
        for example in pair.representation["data"]["examples"]:
            path = Path(training_directory) / "episodes" / example["file"]
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != example["file_sha256"]
            ):
                raise ValueError(
                    "Representation pretraining episode differs from supplied collection"
                )
    if pair.adapter.privileged_oracle:
        fit, outer, val = map(PrivilegedOracleRecords, (fit, outer, val))
    bindings = {
        "scene_manifest_sha256": scene_hash,
        "training_collection_sha256": collection_sha256(training_directory),
        "validation_collection_sha256": collection_sha256(validation_directory),
    }
    return settings, pair, fit, outer, val, norm, bindings


def _check_bindings(saved, bindings, norm):
    for key, value in bindings.items():
        if saved.get(key) != value:
            raise ValueError(f"Checkpoint and supplied {key} differ")
    if saved["normalisation"] != norm.to_dict():
        raise ValueError("Checkpoint normalisation differs from fit allocation")


def train_manipulation(config, training_directory, validation_directory, output):
    out = new_run(output)
    try:
        torch.manual_seed(config.get("seed", 0))
        seed = config.get("seed", 0)
        settings, pair, fit, outer, val, norm, bindings = _corpora(
            config, training_directory, validation_directory
        )
        producer, consumer, factory, adapter = (
            pair.producer,
            pair.consumer,
            pair.consumer_factory,
            pair.adapter,
        )
        write_json(
            out / "run.json",
            {
                "config": config,
                "environment": environment(),
                **bindings,
                "normalisation": norm.to_dict(),
                "condition": pair.condition,
                "fit_families": sorted({x["family_id"] for x in fit.metadata}),
                "outer_families": sorted({x["family_id"] for x in outer.metadata}),
                "validation_families": sorted({x["family_id"] for x in val.metadata}),
            },
        )
        warm_start = None
        if config.get("initial_checkpoint"):
            path = Path(config["initial_checkpoint"])
            saved = torch.load(path, map_location=settings.device, weights_only=False)
            if saved.get("kind") != "manipulation":
                raise ValueError("Warm start requires a manipulation checkpoint")
            _check_bindings(saved, bindings, norm)
            if (
                saved["condition"] != pair.condition
                or saved["effective_model"] != pair.model_config
            ):
                raise ValueError("Warm-start condition/model differs")
            if pair.representation is not None:
                if (saved.get("representation") or {}).get("producer_hash") != pair.representation[
                    "producer_hash"
                ]:
                    raise ValueError(
                        "Warm-start representation checkpoint differs from frozen pretraining"
                    )
                if saved["producer_hash"] != pair.representation["producer_hash"]:
                    raise ValueError(
                        "Warm-start frozen representation values differ from pretraining"
                    )
            producer.load_state_dict(saved["producer"])
            if module_hash(producer) != saved["producer_hash"]:
                raise ValueError("Warm-start producer hash mismatch")
            if config.get("regime") == "joint":
                if saved.get("consumer") is None:
                    raise ValueError("Persistent continuation requires a source resident consumer")
                consumer.load_state_dict(saved["consumer"])
                if module_hash(consumer) != saved["consumer_hash"]:
                    raise ValueError("Warm-start consumer hash mismatch")
            source_record = path.parent / "training.json"
            prior = __import__("json").loads(source_record.read_text())
            warm_start = {
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "training_sha256": hashlib.sha256(source_record.read_bytes()).hexdigest(),
                "costs": prior["costs"],
            }
        progress_interval = config.get("progress_interval", 0)
        if type(progress_interval) is not int or progress_interval < 0:
            raise ValueError("Progress interval must be a nonnegative integer")
        progress_start = time.perf_counter()

        def progress(update, loss):
            if update % progress_interval and update != settings.updates:
                return
            cache = fit.episode_cache
            write_json(
                out / "progress.json",
                {
                    "update": update,
                    "requested_updates": settings.updates,
                    "training_loss": float(loss),
                    "elapsed_seconds": time.perf_counter() - progress_start,
                    "episode_cache_payload_bytes": cache.bytes_used if cache else 0,
                    "episode_cache_hits": cache.hits if cache else 0,
                    "episode_cache_misses": cache.misses if cache else 0,
                    "status": "training; checkpoint selection/completion still pending",
                },
            )

        best = None
        best_loss = float("inf")
        selection = []
        regime = config["regime"]
        if regime in {"joint", "reset"}:
            probe = val.batch(slice(0, min(32, len(val))), settings.device)
            snapshot_settings = TrainConfig(
                **config.get(
                    "snapshot_training",
                    {**config["training"], "updates": max(1, max(settings.checkpoints))},
                )
            )
            snapshot_learners = int(config.get("snapshot_learners", 2))
            if regime == "reset" and snapshot_learners < 2:
                raise ValueError(
                    "Reset snapshots require multiple independent development learners"
                )

            def snapshot(update, frozen):
                checkpoint_path = out / "snapshots" / f"producer-{update}.pt"
                checkpoint_path.parent.mkdir(exist_ok=True)
                torch.save(
                    {
                        "producer": frozen.state_dict(),
                        "producer_hash": module_hash(frozen),
                        "config": config,
                        "update": update,
                        **bindings,
                    },
                    checkpoint_path,
                )
                trials = [
                    acquire(
                        frozen,
                        factory,
                        adapter,
                        fit,
                        val,
                        snapshot_settings,
                        seed=seed_for("development-consumer", i),
                    )
                    for i in range(snapshot_learners)
                ]
                return {
                    "curves": [r.curve for r in trials],
                    "costs": {
                        "flops": sum(r.costs["flops"] for r in trials),
                        "elapsed_seconds": sum(r.costs["elapsed_seconds"] for r in trials),
                    },
                }

            consumer, record = ordinary_training(
                producer,
                consumer,
                factory,
                adapter,
                fit,
                outer,
                val,
                settings,
                regime=regime,
                seed=seed,
                reset_period=config.get("reset_period", 128),
                selection_interval=config.get("selection_interval", 128),
                probe=probe,
                probe_task_ids=val.task_ids[: len(probe["state"])],
                snapshot_interval=config.get("snapshot_interval"),
                snapshot_callback=snapshot if regime == "reset" else None,
                progress_callback=progress if progress_interval else None,
            )
        elif regime == "acquisition":
            iterations = config.get("outer_iterations", 2000)

            def select(iteration, frozen, record):
                nonlocal best, best_loss
                if (iteration + 1) % config.get(
                    "selection_interval", 100
                ) and iteration + 1 != iterations:
                    return
                trials = [
                    acquire(
                        frozen,
                        factory,
                        adapter,
                        fit,
                        val,
                        settings,
                        seed=seed_for("development-consumer", i),
                    )
                    for i in range(config.get("development_learners", 4))
                ]
                losses = [row["action_l1"] for result in trials for row in result.curve]
                loss = sum(losses) / len(losses)
                selection.append(
                    {
                        "iteration": iteration + 1,
                        "action_l1": loss,
                        "costs": {
                            "flops": sum(r.costs["flops"] for r in trials),
                            "elapsed_seconds": sum(r.costs["elapsed_seconds"] for r in trials),
                        },
                    }
                )
                if loss < best_loss:
                    best_loss = loss
                    best = {k: v.detach().cpu().clone() for k, v in frozen.state_dict().items()}

            logs = acquisition_training(
                producer,
                factory,
                adapter,
                fit,
                outer,
                settings,
                iterations=iterations,
                learners=config.get("outer_learners", 4),
                seed=seed,
                callback=select,
                outer_query_records=config.get("outer_query_records", 32),
            )
            if best is None:
                raise RuntimeError("No development selection checkpoint")
            producer.load_state_dict(best)
            consumer = None
            record = {"regime": "acquisition", "trace": logs, "costs": training_costs(logs)}
            selection_flops = sum(row["costs"]["flops"] for row in selection)
            record["costs"]["selection_flops"] = selection_flops
            record["costs"]["flops"] += selection_flops
            record["costs"]["selection_seconds"] = sum(
                row["costs"]["elapsed_seconds"] for row in selection
            )
        else:
            raise ValueError("Unknown regime")
        record["warm_start"] = warm_start
        record["costs"]["flops_including_warm_start"] = record["costs"]["flops"] + (
            warm_start["costs"].get("flops_including_warm_start", warm_start["costs"]["flops"])
            if warm_start
            else 0
        )
        if pair.representation:
            record["representation_costs"] = pair.representation["costs"]
            record["costs"]["flops_including_representation"] = (
                record["costs"]["flops_including_warm_start"]
                + pair.representation["costs"]["flops"]
            )
        checkpoint = {
            "kind": "manipulation",
            "producer": producer.state_dict(),
            "consumer": consumer.state_dict() if consumer is not None else None,
            "producer_hash": module_hash(producer),
            "consumer_hash": module_hash(consumer) if consumer is not None else None,
            "config": config,
            "condition": pair.condition,
            "effective_model": pair.model_config,
            "representation": pair.representation,
            "normalisation": norm.to_dict(),
            "selection": selection,
            "environment": environment(),
            **bindings,
        }
        torch.save(checkpoint, out / "checkpoint.pt")
        write_json(out / "training.json", record)
        write_json(
            out / "complete.json",
            {
                "status": "complete",
                "producer_hash": checkpoint["producer_hash"],
                "physical_student_gate": "not measured by behavioural-cloning loss; run closed-loop evaluation",
            },
        )
        return {"output": str(out), "producer_hash": checkpoint["producer_hash"]}
    except Exception as exc:
        write_json(out / "failed.json", {"status": "failed", "error": repr(exc)})
        raise


def acquisition_evaluation(
    checkpoint,
    training_directory,
    validation_directory,
    scene_manifest,
    output,
    config,
    final=False,
):
    from language_regularisation.data.manipulation.manifests import load_manifest
    from language_regularisation.data.manipulation.scenes import SceneSpec
    from language_regularisation.environments.manipulation import (
        PhysicsConfig,
        YAMEnvironment,
        render_exemplar,
    )
    from language_regularisation.evaluation.manipulation.rollouts import evaluate_policy

    declaration = load_manifest(scene_manifest)
    settings = TrainConfig(**config["training"])
    saved = torch.load(checkpoint, map_location=settings.device, weights_only=False)
    if (
        saved.get("kind") != "manipulation"
        or declaration["sha256"] != saved["scene_manifest_sha256"]
    ):
        raise ValueError("Checkpoint and physical scene declaration differ")
    _, pair, fit, _outer, val, normalisation, bindings = _corpora(
        {**saved["config"], "training": config["training"]},
        training_directory,
        validation_directory,
        saved.get("representation"),
        evaluate=True,
    )
    _check_bindings(saved, bindings, normalisation)
    producer = pair.producer
    producer.load_state_dict(saved["producer"])
    if module_hash(producer) != saved["producer_hash"]:
        raise ValueError("Producer hash mismatch")
    out = new_run(output)
    physics = PhysicsConfig(**declaration["physics"])
    splits = ["test_id", "test_ood", "ood_hard"] if final else ["val_id"]
    seeds = config.get(
        "learner_seeds",
        [
            seed_for("final-consumer" if final else "development-consumer", i)
            for i in range(10 if final else 2)
        ],
    )
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Nonempty independent learner seeds required")
    forbidden = {
        seed_for("outer-learner", saved["config"].get("seed", 0), t, i)
        for t in range(saved["config"].get("outer_iterations", 0))
        for i in range(saved["config"].get("outer_learners", 4))
    }
    if final:
        forbidden.update(
            seed_for("development-consumer", i)
            for i in range(
                max(
                    saved["config"].get("development_learners", 4),
                    saved["config"].get("snapshot_learners", 2),
                )
            )
        )
        if set(seeds) & forbidden:
            raise ValueError("Final learner seeds overlap development or training")
    results = []
    for seed in seeds:

        def physical_checkpoint(step, producer, consumer, learner_seed=seed):
            metrics = {}
            for split in splits:
                trials = []
                for row in declaration["splits"][split]:
                    scene = SceneSpec.from_dict(row["scene"])
                    exemplar = render_exemplar(
                        scene.target, row["exemplar_seed"], physics.diameters
                    )
                    with YAMEnvironment(scene, physics) as world:
                        trial = evaluate_policy(
                            world,
                            producer,
                            consumer,
                            normalisation,
                            exemplar,
                            device=settings.device,
                            oracle_factors=scene.target.tuple
                            if pair.adapter.privileged_oracle
                            else None,
                        )
                    trial["record_id"] = row["record_id"]
                    trials.append(trial)
                write_json(out / f"rollouts-{learner_seed}-{step}-{split}.json", trials)
                metrics[split + "_lift_success"] = sum(r["success"] for r in trials) / len(trials)
                metrics[split + "_wrong_pickup"] = sum(
                    r["wrong_object_pickup"] for r in trials
                ) / len(trials)
            return metrics

        result = acquire(
            producer,
            pair.consumer_factory,
            pair.adapter,
            fit,
            val,
            settings,
            seed=seed,
            checkpoint_evaluator=physical_checkpoint,
        )
        row = {
            "generator_seed": saved["config"].get("seed", 0),
            "learner_seed": seed,
            "curve": result.curve,
            "costs": result.costs,
        }
        results.append(row)
        write_json(out / f"learner-{seed}.json", row)
        torch.save(
            {
                "kind": "manipulation_consumer",
                "consumer": result.consumer.state_dict(),
                "consumer_hash": module_hash(result.consumer),
                "producer_hash": saved["producer_hash"],
                "normalisation": saved["normalisation"],
                **bindings,
                "learner_seed": seed,
                "updates": settings.updates,
            },
            out / f"consumer-{seed}.pt",
        )
    write_json(
        out / "acquisition.json",
        {
            "status": "complete",
            "final": final,
            "replicates": results,
            "config": config,
            "producer_hash": saved["producer_hash"],
            **bindings,
        },
    )
    return {"output": str(out), "consumers": len(results), "final": final}
