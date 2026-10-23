"""Frozen-interface acquisition with entirely fresh consumers and paired data order."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.common.provenance import frozen_values, module_hash, seed_for

from .core import BatchSchedule


@dataclass
class AcquisitionResult:
    consumer: torch.nn.Module
    curve: list[dict]
    producer_hash: str
    learner_seed: int
    costs: dict


def fresh_consumer(factory, seed, device="cpu"):
    with torch.random.fork_rng(
        devices=list(range(torch.cuda.device_count()))
        if (torch.cuda.is_initialized() or str(device).startswith("cuda"))
        else []
    ):
        torch.manual_seed(seed)
        result = factory().to(device)
    return result


def assert_fresh_consumer(producer, consumer):
    def pointers(module):
        return {
            value.untyped_storage().data_ptr()
            for value in list(module.parameters()) + list(module.buffers())
            if value.numel()
        }

    if pointers(producer) & pointers(consumer):
        raise ValueError("Fresh consumer aliases producer parameter or buffer storage")


def evaluate(producer, consumer, adapter, records, batch_size=64, device="cpu"):
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    modes = {m: m.training for m in consumer.modules()}
    consumer.eval()
    totals = {}
    count = 0
    episode_results = {}
    try:
        with frozen_values(producer, detach=True):
            for start in range(0, len(records), batch_size):
                batch = records.batch(slice(start, start + batch_size), device)
                program = adapter.produce(producer, batch).detached().validate(hard=True)
                prediction = adapter.predict(consumer, batch, program)
                n = min(batch_size, len(records) - start)
                if hasattr(adapter, "exact_matches"):
                    correct = adapter.exact_matches(prediction, batch).tolist()
                    for identifier, ok in zip(records.record_ids[start : start + n], correct):
                        episode = identifier.rsplit("::q", 1)[0]
                        episode_results[episode] = episode_results.get(episode, True) and ok
                for key, value in adapter.metrics(prediction, batch).items():
                    totals[key] = totals.get(key, 0) + n * value
                count += n
    finally:
        for module, mode in modes.items():
            module.training = mode
    result = {k: v / count for k, v in totals.items()}
    if episode_results:
        result["all_query_accuracy"] = sum(episode_results.values()) / len(episode_results)
    return result


def acquire(
    producer,
    factory,
    adapter,
    fit,
    query,
    config,
    *,
    seed,
    order_seed=None,
    extra_queries=None,
    checkpoint_evaluator=None,
):
    fit.assert_inner()
    if set(fit.record_ids) & set(query.record_ids):
        raise ValueError("Inner and query execution records overlap")
    if query.partition not in {
        "val_id",
        "test_id",
        "test_ood",
        "test_published",
        "train_outer_query",
    }:
        raise ValueError("Invalid query partition")
    consumer = fresh_consumer(factory, seed, config.device)
    assert_fresh_consumer(producer, consumer)
    optimiser_class = torch.optim.Adam if config.optimiser == "adam" else torch.optim.SGD
    optimiser = optimiser_class(consumer.parameters(), lr=config.learning_rate)
    schedule = BatchSchedule(
        len(fit),
        config.batch_size,
        order_seed if order_seed is not None else seed_for("order", seed),
    )
    curve = []
    seen = set()
    start = time.perf_counter()
    updates = 0
    if "query" in (extra_queries or {}):
        raise ValueError("Reserved extra-query name")
    queries = {"query": query, **(extra_queries or {})}
    seen_query_ids = set()
    for dataset in queries.values():
        if dataset.partition not in {
            "val_id",
            "test_id",
            "test_ood",
            "test_published",
            "train_outer_query",
        }:
            raise ValueError("Invalid extra query partition")
        if (set(dataset.record_ids) & set(fit.record_ids)) or (
            set(dataset.example_ids) & set(fit.example_ids)
        ):
            raise ValueError("Inner and extra query execution records overlap")
        if set(dataset.record_ids) & seen_query_ids:
            raise ValueError("Query partitions overlap")
        seen_query_ids.update(dataset.record_ids)
    source_hash = module_hash(producer)
    with torch.random.fork_rng(
        devices=list(range(torch.cuda.device_count())) if config.device.startswith("cuda") else []
    ):
        torch.manual_seed(seed_for("learning", seed))
        with frozen_values(producer, detach=True), FlopCounterMode(display=False) as counter:
            for step in range(config.updates + 1):
                if step in config.checkpoints:
                    row = {
                        "updates": step,
                        "examples_seen": step * config.batch_size,
                        "distinct_examples": len(seen),
                        "elapsed_seconds": time.perf_counter() - start,
                        "flops": int(counter.get_total_flops()),
                        "learner_seed": seed,
                        "producer_hash": source_hash,
                    }
                    for name, dataset in queries.items():
                        metrics = evaluate(
                            producer,
                            consumer,
                            adapter,
                            dataset,
                            config.query_batch_size,
                            config.device,
                        )
                        row.update(
                            {
                                (k if name == "query" else name + "_" + k): v
                                for k, v in metrics.items()
                            }
                        )
                    if checkpoint_evaluator is not None:
                        consumer_before = module_hash(consumer)
                        row.update(checkpoint_evaluator(step, producer, consumer))
                        if module_hash(consumer) != consumer_before:
                            raise RuntimeError("Checkpoint evaluator mutated consumer state")
                    curve.append(row)
                if step == config.updates:
                    break
                indices = schedule.next()
                seen.update(fit.example_ids[int(i)] for i in indices)
                batch = fit.batch(indices, config.device)
                program = adapter.produce(producer, batch).detached().validate(hard=True)
                # Re-enable gradients only for the independent consumer.
                with torch.enable_grad():
                    consumer.train()
                    optimiser.zero_grad(set_to_none=True)
                    loss = adapter.loss(adapter.predict(consumer, batch, program), batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite acquisition loss")
                    loss.backward()
                    if config.gradient_clip:
                        torch.nn.utils.clip_grad_norm_(consumer.parameters(), config.gradient_clip)
                    optimiser.step()
                    updates += 1
            costs = {
                "consumer_updates": updates,
                "examples_seen": updates * config.batch_size,
                "distinct_examples": len(seen),
                "elapsed_seconds": time.perf_counter() - start,
                "flops": int(counter.get_total_flops()),
                "flops_basis": "PyTorch FlopCounter supported operators, including production and evaluation; unsupported operators uncounted",
                "consumer_parameters": sum(p.numel() for p in consumer.parameters()),
            }
    return AcquisitionResult(consumer, curve, source_hash, seed, costs)
