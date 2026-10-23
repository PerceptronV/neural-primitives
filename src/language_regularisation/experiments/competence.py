"""Predeclared final-checkpoint ACT competence training, with exact resumable state.

AdamW/warmup/cosine and the compact CVAE are a separately labelled development
recipe. Validation is performed once after training; it never selects a checkpoint.
"""

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.common.provenance import environment, module_hash, seed_for, write_json
from language_regularisation.training.acquisition import evaluate
from language_regularisation.training.core import BatchSchedule, concatenate_records
from language_regularisation.training.regimes import unique_parameters

from .io import new_run
from .manipulation import _corpora


def learning_rate_factor(step, updates, warmup, final_ratio):
    if not 0 <= warmup < updates or not 0 < final_ratio <= 1:
        raise ValueError("Invalid warmup/cosine schedule")
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, updates - 1 - warmup))
    return final_ratio + (1 - final_ratio) * (1 + math.cos(math.pi * progress)) / 2


def atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    temporary.replace(path)


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*.py"))
        if "__pycache__" not in p.parts
    }


def fit_competence(
    producer,
    consumer,
    adapter,
    pool,
    settings,
    recipe,
    output,
    *,
    seed,
    binding,
    resume=None,
    checkpoint_builder=None,
):
    """No validation inside this loop; prefetch state is included in recovery files."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    updates = settings.updates
    warmup = recipe.get("warmup_updates", 1000)
    ratio = recipe.get("final_lr_ratio", 0.1)
    learning_rate_factor(0, updates, warmup, ratio)
    if recipe.get("checkpoint_interval", 1000) < 1 or recipe.get("progress_interval", 100) < 1:
        raise ValueError("Checkpoint/progress intervals must be positive")
    parameters = unique_parameters(producer, consumer)
    optimiser = torch.optim.AdamW(
        parameters, lr=settings.learning_rate, weight_decay=recipe.get("weight_decay", 1e-4)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda step: learning_rate_factor(step, updates, warmup, ratio)
    )
    schedule = BatchSchedule(len(pool), settings.batch_size, seed_for("competence-order", seed))
    seen = torch.zeros(len(pool), dtype=torch.bool)
    start_update, prior_flops, prior_seconds = 0, 0, 0.0
    pending = schedule.next()
    if resume is not None:
        if resume["binding"] != binding:
            raise ValueError("Resume configuration, source or corpus binding differs")
        producer.load_state_dict(resume["producer"])
        consumer.load_state_dict(resume["consumer"])
        optimiser.load_state_dict(resume["optimiser"])
        scheduler.load_state_dict(resume["scheduler"])
        schedule.order = resume["order"].cpu()
        schedule.offset = resume["offset"]
        schedule.rng.set_state(resume["order_rng"].cpu())
        seen = resume["seen"].cpu()
        pending = resume["pending"].cpu() if resume["pending"] is not None else None
        start_update = resume["update"]
        prior_flops, prior_seconds = resume["flops"], resume["elapsed_seconds"]
        torch.set_rng_state(resume["torch_rng"].cpu())
        if str(settings.device).startswith("cuda"):
            torch.cuda.set_rng_state(resume["cuda_rng"].cpu(), settings.device)
        if not 0 <= start_update < updates or pending is None:
            raise ValueError("Resume requires an incomplete recoverable update boundary")
    started = time.perf_counter()
    device = torch.device(settings.device)

    def prepare(indices):
        batch = pool.batch(indices, "cpu")
        return (
            {key: value.pin_memory() for key, value in batch.items()}
            if device.type == "cuda"
            else batch
        )

    with ThreadPoolExecutor(max_workers=1) as prefetch, FlopCounterMode(display=False) as counter:
        future = prefetch.submit(prepare, pending)
        for step in range(start_update, updates):
            indices = pending
            cpu_batch = future.result()
            batch = {key: value.to(device, non_blocking=True) for key, value in cpu_batch.items()}
            pending = schedule.next() if step + 1 < updates else None
            future = prefetch.submit(prepare, pending) if pending is not None else None
            seen[indices] = True
            producer.train()
            consumer.train()
            optimiser.zero_grad(set_to_none=True)
            program = adapter.produce(producer, batch).validate(hard=True)
            prediction = adapter.predict(consumer, batch, program)
            loss = adapter.loss(prediction, batch) + adapter.auxiliary_loss(producer, program)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite competence loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, settings.gradient_clip)
            optimiser.step()
            scheduler.step()
            update = step + 1
            elapsed = prior_seconds + time.perf_counter() - started
            if update % recipe.get("progress_interval", 100) == 0 or update == updates:
                metrics = {
                    "update": update,
                    "requested_updates": updates,
                    "training_loss": float(loss.detach()),
                    "learning_rate_next": scheduler.get_last_lr()[0],
                    "elapsed_seconds": elapsed,
                    "examples_seen": update * settings.batch_size,
                    "distinct_examples": int(seen.sum()),
                    "status": "training; physical validation pending",
                }
                if isinstance(prediction, tuple):
                    actions, mu, logvar = prediction
                    metrics["action_l1"] = float(adapter.loss(actions.detach(), batch))
                    metrics["posterior_kl"] = float(
                        (
                            -0.5
                            * (1 + logvar.detach() - mu.detach().square() - logvar.detach().exp())
                        )
                        .sum(-1)
                        .mean()
                    )
                write_json(output / "progress.json", metrics)
                with (output / "progress.jsonl").open("a") as stream:
                    stream.write(json.dumps(metrics) + "\n")
            if update % recipe.get("checkpoint_interval", 1000) == 0 or update == updates:
                state = {
                    "kind": "manipulation_training_state",
                    "update": update,
                    "binding": binding,
                    "producer": producer.state_dict(),
                    "consumer": consumer.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "order": schedule.order,
                    "offset": schedule.offset,
                    "order_rng": schedule.rng.get_state(),
                    "pending": pending,
                    "seen": seen,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    "flops": prior_flops + int(counter.get_total_flops()),
                    "elapsed_seconds": elapsed,
                }
                atomic_torch_save(state, output / "training-state.pt")
                if checkpoint_builder is not None:
                    atomic_torch_save(checkpoint_builder(update), output / "latest.pt")
        return {
            "updates": updates,
            "examples_seen": updates * settings.batch_size,
            "distinct_examples": int(seen.sum()),
            "flops": prior_flops + int(counter.get_total_flops()),
            "elapsed_seconds": prior_seconds + time.perf_counter() - started,
            "flops_basis": "PyTorch supported operators during training; unsupported operations uncounted",
        }


def train_competence(config, training_directory, validation_directory, output):
    out = new_run(output)
    try:
        if config.get("regime") != "joint" or config.get("initial_checkpoint"):
            raise ValueError(
                "Competence recipe is scratch joint training; use resume_from for recovery"
            )
        torch.set_num_threads(config.get("cpu_threads", 1))
        device = config["training"]["device"]
        if str(device).startswith("cuda"):
            torch.cuda.set_device(device)
        torch.manual_seed(config.get("seed", 0))
        torch.set_float32_matmul_precision("high")
        settings, pair, fit, outer, val, normalisation, bindings = _corpora(
            config, training_directory, validation_directory
        )
        pool = concatenate_records(fit, outer, partition="train_fit")
        recipe = config["competence_recipe"]
        clean_config = {k: v for k, v in config.items() if k != "resume_from"}
        binding = {
            "config": clean_config,
            "collections": bindings,
            "normalisation": normalisation.to_dict(),
            "sources": source_hashes(),
        }
        write_json(
            out / "run.json",
            {
                "config": config,
                "environment": environment(),
                **bindings,
                "normalisation": normalisation.to_dict(),
                "training_frames": len(pool),
                "validation_frames": len(val),
                "selection": "predeclared final update; no validation selection",
            },
        )
        producer, consumer = pair.producer, pair.consumer

        def checkpoint(update):
            return {
                "kind": "manipulation",
                "producer": producer.state_dict(),
                "consumer": consumer.state_dict(),
                "producer_hash": module_hash(producer),
                "consumer_hash": module_hash(consumer),
                "config": clean_config,
                "condition": pair.condition,
                "effective_model": pair.model_config,
                "representation": pair.representation,
                "normalisation": normalisation.to_dict(),
                "selection": {"rule": "predeclared final update", "update": update},
                "environment": environment(),
                **bindings,
            }

        resume = (
            torch.load(config["resume_from"], map_location=device, weights_only=False)
            if config.get("resume_from")
            else None
        )
        if resume is None:
            atomic_torch_save(checkpoint(0), out / "initial.pt")
        costs = fit_competence(
            producer,
            consumer,
            pair.adapter,
            pool,
            settings,
            recipe,
            out,
            seed=config.get("seed", 0),
            binding=binding,
            resume=resume,
            checkpoint_builder=checkpoint,
        )
        # Final weights are fixed before any validation result is observed.
        atomic_torch_save(checkpoint(settings.updates), out / "checkpoint.pt")
        torch.set_float32_matmul_precision("highest")
        started = time.perf_counter()
        with FlopCounterMode(display=False) as counter:
            metrics = evaluate(
                producer, consumer, pair.adapter, val, settings.query_batch_size, device
            )
        costs["validation_seconds"] = time.perf_counter() - started
        costs["validation_flops"] = int(counter.get_total_flops())
        costs["flops"] += costs["validation_flops"]
        write_json(
            out / "training.json",
            {
                "costs": costs,
                "optimiser": "adamw",
                "schedule": recipe,
                "selection": "predeclared final update",
                "selected_update": settings.updates,
                "final_validation": metrics,
                "resume_from": config.get("resume_from"),
                "physical_student_gate": "pending full closed-loop evaluation",
            },
        )
        write_json(
            out / "complete.json",
            {
                "status": "complete",
                "updates": settings.updates,
                "producer_hash": module_hash(producer),
                "physical_student_gate": "pending",
            },
        )
        return {"output": str(out), "status": "complete"}
    except BaseException as exc:
        write_json(
            out / "failed.json",
            {
                "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                "error": repr(exc),
            },
        )
        raise
