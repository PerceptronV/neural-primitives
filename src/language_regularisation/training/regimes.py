"""Persistent joint, reset-only, and explicit acquisition producer updates."""

from __future__ import annotations

import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.analysis.interventions import code_statistics, vocabulary_aligned_drift
from language_regularisation.common.provenance import frozen_values, module_hash, seed_for

from .acquisition import evaluate, fresh_consumer
from .core import BatchSchedule, concatenate_records
from .meta import meta_objective


def unique_parameters(*modules):
    return list({id(p): p for m in modules for p in m.parameters()}.values())


def _probe_interface(producer, consumer, adapter, batch, task_ids, previous=None):
    """Fixed development probes: metadata interprets codes but never enters a model."""
    modes = {module: module.training for module in consumer.modules()}
    consumer.eval()
    try:
        with frozen_values(producer, detach=True):
            program = adapter.produce(producer, batch).detached().validate(hard=True)
            result = {
                "resident": adapter.metrics(adapter.predict(consumer, batch, program), batch),
                "channel": program.channel,
                "mask": program.mask.cpu().tolist(),
            }
            if program.channel != "discrete":
                result["continuous_values"] = program.values.cpu().tolist()
                if previous and "continuous_values" in previous:
                    before = torch.tensor(previous["continuous_values"])
                    result["mean_squared_change"] = float(
                        (before - program.values.cpu()).square().mean()
                    )
                return result
            result.update(code_ids=program.ids.cpu().tolist(), usage=code_statistics(program))
            by_code = {}
            if task_ids is not None:
                if len(task_ids) != len(program.values):
                    raise ValueError("Probe task identities must align with development records")
                for ids, mask, task in zip(result["code_ids"], result["mask"], task_ids):
                    key = tuple(token for token, active in zip(ids, mask) if active)
                    by_code.setdefault(key, set()).add(task)
                result["collisions"] = {
                    "distinct_tasks": len(set(task_ids)),
                    "codes_shared_by_distinct_tasks": sum(
                        len(tasks) > 1 for tasks in by_code.values()
                    ),
                    "cross_task_pairs_sharing_code": sum(
                        len(tasks) * (len(tasks) - 1) // 2 for tasks in by_code.values()
                    ),
                }
            if previous and "code_ids" in previous:
                before = torch.tensor(previous["code_ids"])
                after = program.ids.cpu()
                old_mask = torch.tensor(previous["mask"])
                new_mask = program.mask.cpu()
                common = old_mask & new_mask
                if not common.any():
                    raise ValueError("Probe programs have no common active positions")
                drift = vocabulary_aligned_drift(
                    before[common][None], after[common][None], program.values.shape[-1]
                )
                inverse = torch.tensor(drift["inverse_renaming"])
                lengths_changed = (old_mask != new_mask).any(-1)
                drift["raw_program_change"] = float(
                    (lengths_changed | ((before != after) & common).any(-1)).float().mean()
                )
                drift["aligned_program_change"] = float(
                    (lengths_changed | ((before != inverse[after]) & common).any(-1)).float().mean()
                )
                drift["length_change"] = float(lengths_changed.float().mean())
                result["drift"] = drift
            return result
    finally:
        for module, mode in modes.items():
            module.training = mode


def ordinary_training(
    producer,
    consumer,
    factory,
    adapter,
    fit,
    outer_allocation,
    val,
    config,
    *,
    regime="joint",
    seed=0,
    reset_period=128,
    probe=None,
    probe_task_ids=None,
    selection_interval=128,
    snapshot_interval=None,
    snapshot_callback=None,
    progress_callback=None,
):
    """Validation selects resident performance; acquisition never selects a joint producer."""
    if regime not in {"joint", "reset"}:
        raise ValueError("Not an ordinary-task regime")
    if (
        fit.partition != "train_fit"
        or outer_allocation.partition != "train_outer_query"
        or val.partition != "val_id"
    ):
        raise ValueError("Invalid training/validation allocation")
    if reset_period < 1 or selection_interval < 1:
        raise ValueError("Positive lifetimes required")
    if snapshot_callback is not None:
        snapshot_interval = snapshot_interval or 10 * reset_period
        if snapshot_interval < 1 or (regime == "reset" and snapshot_interval % reset_period):
            raise ValueError("Snapshot interval must be a positive multiple of reset lifetime")
    pool = concatenate_records(fit, outer_allocation, partition="train_fit")
    schedule = BatchSchedule(len(pool), config.batch_size, seed_for("task-order", seed))
    producer.to(config.device)
    consumer.to(config.device)
    # NEO may tie resident and reference in joint. Reset branch must be separated.
    if regime == "reset" and any(
        id(p) in {id(q) for q in producer.parameters()} for p in consumer.parameters()
    ):
        raise ValueError("Reset consumer must be separate from complete NEO producer")
    optimiser_class = torch.optim.Adam if config.optimiser == "adam" else torch.optim.SGD
    optimiser = optimiser_class(unique_parameters(producer, consumer), lr=config.learning_rate)
    trace = []
    best = None
    best_score = float("-inf")
    seen = set()
    snapshots = []
    previous_probe = None

    def snapshot(update):
        before = module_hash(producer)
        with frozen_values(producer, detach=True):
            result = snapshot_callback(update, producer)
        if not isinstance(result, dict):
            raise TypeError("Snapshot callback must return diagnostic metrics and costs")
        snapshots.append({"update": update, "producer_hash": before, **result})

    start = time.perf_counter()
    with FlopCounterMode(display=False) as counter:
        if probe is not None:
            previous_probe = _probe_interface(producer, consumer, adapter, probe, probe_task_ids)
            trace.append({"event": "initial", "update": 0, "probe": previous_probe})
        if snapshot_callback is not None:
            snapshot(0)
        for step in range(config.updates):
            if regime == "reset" and step and step % reset_period == 0:
                previous = None
                if probe is not None:
                    previous = _probe_interface(
                        producer, consumer, adapter, probe, probe_task_ids, previous_probe
                    )
                consumer = fresh_consumer(
                    factory, seed_for("reset", seed, step // reset_period), config.device
                )
                # Preserve producer Adam state; reset all consumer state.
                old = optimiser
                optimiser = optimiser_class(
                    unique_parameters(producer, consumer), lr=config.learning_rate
                )
                for p in producer.parameters():
                    if p in old.state:
                        optimiser.state[p] = old.state[p]
                after = (
                    _probe_interface(producer, consumer, adapter, probe, probe_task_ids, previous)
                    if probe is not None
                    else None
                )
                previous_probe = after
                trace.append(
                    {
                        "event": "reset",
                        "update": step,
                        "producer_hash": module_hash(producer),
                        "before_reset": previous,
                        "after_reset": after,
                        "probe_ids": previous.get("code_ids") if previous else None,
                    }
                )
            indices = schedule.next()
            seen.update(pool.example_ids[int(i)] for i in indices)
            batch = pool.batch(indices, config.device)
            producer.train()
            consumer.train()
            optimiser.zero_grad(set_to_none=True)
            program = adapter.produce(producer, batch).validate(hard=True)
            loss = adapter.loss(
                adapter.predict(consumer, batch, program), batch
            ) + adapter.auxiliary_loss(producer, program)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite ordinary task loss")
            loss.backward()
            if config.gradient_clip:
                torch.nn.utils.clip_grad_norm_(
                    unique_parameters(producer, consumer), config.gradient_clip
                )
            optimiser.step()
            if progress_callback is not None:
                progress_callback(step + 1, loss.detach())
            age = (step % reset_period) + 1 if regime == "reset" else step + 1
            # Reset checkpoints compare identical consumer ages only.
            select = (step + 1) % selection_interval == 0 and (
                regime == "joint" or age == reset_period
            )
            if select or (step + 1 == config.updates and regime == "joint"):
                producer.eval()
                metrics = evaluate(
                    producer, consumer, adapter, val, config.query_batch_size, config.device
                )
                score = metrics.get("exact_accuracy", -metrics.get("action_l1", float("inf")))
                row = {"event": "validation", "update": step + 1, "consumer_age": age, **metrics}
                if probe is not None:
                    pp = _probe_interface(
                        producer, consumer, adapter, probe, probe_task_ids, previous_probe
                    )
                    row["probe"] = pp
                    row["probe_ids"] = pp.get("code_ids")
                    previous_probe = pp
                trace.append(row)
                if score > best_score:
                    best_score = score
                    best = {
                        "producer": {
                            k: v.detach().cpu().clone() for k, v in producer.state_dict().items()
                        },
                        "consumer": {
                            k: v.detach().cpu().clone() for k, v in consumer.state_dict().items()
                        },
                        "update": step + 1,
                        "metrics": metrics,
                    }
            if (
                snapshot_callback is not None
                and (regime != "reset" or age == reset_period)
                and ((step + 1) % snapshot_interval == 0 or step + 1 == config.updates)
            ):
                snapshot(step + 1)
    if best is None:
        raise ValueError("Budget contains no selection checkpoint at a fixed reset age")
    producer.load_state_dict(best["producer"])
    consumer.load_state_dict(best["consumer"])
    return consumer, {
        "regime": regime,
        "optimiser": config.optimiser,
        "selection": "resident ID task performance at fixed age"
        if regime == "reset"
        else "resident ID task performance",
        "trace": trace,
        "snapshots": snapshots,
        "snapshot_interval": snapshot_interval,
        "snapshot_use": "diagnostic only; never checkpoint selection",
        "selected_update": best["update"],
        "selected_metrics": best["metrics"],
        "costs": {
            "updates": config.updates,
            "examples_seen": config.updates * config.batch_size,
            "distinct_examples": len(seen),
            "elapsed_seconds": time.perf_counter() - start,
            "flops": int(counter.get_total_flops()),
            "diagnostic_acquisition_flops": sum(
                row.get("costs", {}).get("flops", 0) for row in snapshots
            ),
            "diagnostic_acquisition_seconds": sum(
                row.get("costs", {}).get("elapsed_seconds", 0) for row in snapshots
            ),
            "flops_basis": "PyTorch supported operators including ordinary backward, probes, selection and snapshot diagnostics; unsupported operators uncounted",
        },
    }


def acquisition_training(
    producer,
    factory,
    adapter,
    fit,
    outer_query,
    config,
    *,
    iterations=2000,
    learners=4,
    seed=0,
    producer_lr=2e-4,
    callback=None,
    outer_query_records=128,
):
    if learners < 2 or iterations < 1 or outer_query_records < 1:
        raise ValueError(
            "Several fresh initialisations and positive outer/query budgets are required"
        )
    optimiser = torch.optim.Adam(producer.parameters(), lr=producer_lr)
    logs = []
    for iteration in range(iterations):
        seeds = tuple(seed_for("outer-learner", seed, iteration, i) for i in range(learners))
        optimiser.zero_grad(set_to_none=True)
        query_rng = torch.Generator().manual_seed(seed_for("outer-query", seed, iteration))
        selected = torch.randperm(len(outer_query), generator=query_rng)[
            : min(outer_query_records, len(outer_query))
        ]
        query_trial = outer_query.subset(selected)
        iteration_started = time.perf_counter()
        loss, record = meta_objective(
            producer, factory, adapter, fit, query_trial, config, seeds=seeds, backward=True
        )
        record["outer_query_records"] = len(query_trial)
        with FlopCounterMode(display=False) as outer_counter:
            if config.gradient_clip:
                torch.nn.utils.clip_grad_norm_(producer.parameters(), config.gradient_clip)
            optimiser.step()
        record["flops_outer_optimiser"] = int(outer_counter.get_total_flops())
        record["flops_total_training"] = (
            record["flops_before_outer_backward"] + record["flops_outer_optimiser"]
        )
        record.update(
            iteration=iteration,
            outer_loss=float(loss.detach()),
            producer_hash=module_hash(producer),
        )
        logs.append(record)
        if callback:
            selection = callback(iteration, producer, record)
            if selection is not None:
                record["selection_diagnostics"] = selection
                record["flops_total_training"] += selection.get("costs", {}).get("flops", 0)
        record["elapsed_seconds_including_selection"] = time.perf_counter() - iteration_started
    return logs
