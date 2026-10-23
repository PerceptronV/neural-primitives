"""Higher-order learning-curve objective over multiple fresh consumers."""

from __future__ import annotations

import time
from functools import partial

import torch
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.common.provenance import frozen_values, seed_for

from .acquisition import assert_fresh_consumer, fresh_consumer
from .core import BatchSchedule
from .functional import clip_gradients, differentiable_adam_step


def _functional_consumer(module, parameters, buffers, *inputs):
    return functional_call(module, (parameters, buffers), inputs, strict=True)


def _batch_loss(producer, consumer, parameters, buffers, adapter, batch, recompute):
    """Recompute activations with the original mode and explicit functional weights."""
    names = tuple(parameters)
    training = consumer.training

    def calculate(*values):
        previous = consumer.training
        fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        consumer.train(training)
        try:
            # Recompute may run after meta_objective has restored global backends.
            # Keep the identical differentiable attention implementation locally.
            with sdpa_kernel(SDPBackend.MATH):
                call = partial(_functional_consumer, consumer, dict(zip(names, values)), buffers)
                program = adapter.produce(producer, batch).validate(hard=True)
                return adapter.loss(
                    adapter.predict(call, batch, program), batch
                ) + adapter.auxiliary_loss(producer, program)
        finally:
            consumer.train(previous)
            torch.backends.mha.set_fastpath_enabled(fastpath)

    if recompute:
        return checkpoint(calculate, *parameters.values(), use_reentrant=False)
    return calculate(*parameters.values())


def meta_objective(
    producer,
    factory,
    adapter,
    fit,
    outer_query,
    config,
    *,
    seeds,
    weights=None,
    order_seed=None,
    backward=False,
):
    fit.assert_inner()
    if outer_query.partition != "train_outer_query":
        raise ValueError("outer queries must be train_outer_query")
    if (set(fit.record_ids) & set(outer_query.record_ids)) or (
        set(fit.example_ids) & set(outer_query.example_ids)
    ):
        raise ValueError("Outer and inner records overlap")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Use at least two distinct independent learner seeds")
    checkpoints = config.checkpoints
    weights = weights or tuple(1 / len(checkpoints) for _ in checkpoints)
    if len(weights) != len(checkpoints) or min(weights) < 0 or abs(sum(weights) - 1) > 1e-8:
        raise ValueError("Learning-curve weights must be a non-negative probability vector")
    weight_by_step = dict(zip(checkpoints, weights))
    losses = []
    rows = []
    start = time.perf_counter()
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with (
            frozen_values(producer, detach=False),
            sdpa_kernel(SDPBackend.MATH),
            FlopCounterMode(display=False) as counter,
        ):
            for seed in seeds:
                # Each replica gets independent weights and stochastic training;
                # all candidate methods share these same predeclared namespaces.
                with torch.random.fork_rng(
                    devices=list(range(torch.cuda.device_count()))
                    if config.device.startswith("cuda")
                    else []
                ):
                    torch.manual_seed(seed_for("learning", seed))
                    consumer = fresh_consumer(factory, seed, config.device)
                    assert_fresh_consumer(producer, consumer)
                    params = dict(consumer.named_parameters())
                    buffers = {k: v.clone() for k, v in consumer.named_buffers()}
                    initial_buffers = {k: v.clone() for k, v in buffers.items()}
                    state = None
                    schedule = BatchSchedule(
                        len(fit),
                        config.batch_size,
                        order_seed if order_seed is not None else seed_for("order", seed),
                    )
                    weighted = []
                    seen_examples = set()

                    for step in range(config.updates + 1):
                        if step in checkpoints:
                            consumer.eval()
                            parts = []
                            for start_index in range(0, len(outer_query), config.query_batch_size):
                                batch = outer_query.batch(
                                    slice(start_index, start_index + config.query_batch_size),
                                    config.device,
                                )
                                loss = _batch_loss(
                                    producer,
                                    consumer,
                                    params,
                                    buffers,
                                    adapter,
                                    batch,
                                    config.checkpoint_activations,
                                )
                                count = min(config.query_batch_size, len(outer_query) - start_index)
                                parts.append(loss * count / len(outer_query))
                            if any(
                                not torch.equal(buffers[k], initial_buffers[k]) for k in buffers
                            ):
                                raise RuntimeError("Query evaluation mutated consumer buffers")
                            query_loss = sum(parts)
                            weighted.append(weight_by_step[step] * query_loss)
                            rows.append(
                                {
                                    "seed": seed,
                                    "updates": step,
                                    "query_loss": float(query_loss.detach()),
                                    "examples_seen": step * config.batch_size,
                                    "distinct_examples": len(seen_examples),
                                }
                            )
                        if step == config.updates:
                            break
                        consumer.train()
                        indices = schedule.next()
                        seen_examples.update(fit.example_ids[int(i)] for i in indices)
                        batch = fit.batch(indices, config.device)
                        loss = _batch_loss(
                            producer,
                            consumer,
                            params,
                            buffers,
                            adapter,
                            batch,
                            config.checkpoint_activations,
                        )
                        raw = torch.autograd.grad(
                            loss, tuple(params.values()), create_graph=True, allow_unused=True
                        )
                        grads = {
                            k: (g if g is not None else torch.zeros_like(params[k]))
                            for k, g in zip(params, raw)
                        }
                        grads = clip_gradients(grads, config.gradient_clip)
                        if config.optimiser == "adam":
                            params, state = differentiable_adam_step(
                                params, grads, state, lr=config.learning_rate
                            )
                        else:
                            params = {
                                k: p - config.learning_rate * grads[k] for k, p in params.items()
                            }
                        if any(not torch.equal(buffers[k], initial_buffers[k]) for k in buffers):
                            raise RuntimeError(
                                "Mutable consumer buffers need an explicit functional state protocol"
                            )
                    replica_loss = sum(weighted)
                    if not torch.isfinite(replica_loss):
                        raise FloatingPointError("Non-finite meta objective")
                    if backward:
                        (replica_loss / len(seeds)).backward()
                        losses.append(replica_loss.detach())
                        # Release this learner's graph before constructing the next.
                        del (
                            weighted,
                            parts,
                            params,
                            state,
                            grads,
                            raw,
                            loss,
                            query_loss,
                            replica_loss,
                        )
                    else:
                        losses.append(replica_loss)
            objective = torch.stack(losses).mean()
            if not torch.isfinite(objective):
                raise FloatingPointError("Non-finite meta objective")
            log = {
                "learner_seeds": list(seeds),
                "curve": rows,
                "consumer_updates": len(seeds) * config.updates,
                "elapsed_seconds": time.perf_counter() - start,
                "flops_before_outer_backward": int(counter.get_total_flops()),
                "flops_include_outer_backward": backward,
                "replica_gradient_accumulation": backward,
                "activation_recomputation": config.checkpoint_activations,
                "estimator": "full higher-order unroll, hard-forward categorical surrogate for discrete channels",
                "inner_optimiser": config.optimiser,
                "flops_basis": "PyTorch FlopCounter supported operators; unsupported operators uncounted",
            }
            return objective, log
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
