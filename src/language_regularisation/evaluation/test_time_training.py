"""Support-only parameter adaptation with a fresh checkpoint copy per task/fold."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, seed_for


@dataclass(frozen=True)
class AdaptationConfig:
    updates: int = 10
    learning_rate: float = 2e-4
    optimiser: str = "adam"
    gradient_clip: float = 2.0
    pad_id: int = 0
    seed: int = 0
    max_executor_example_calls: int | None = None

    def __post_init__(self):
        if self.updates < 0 or self.learning_rate <= 0 or self.gradient_clip < 0:
            raise ValueError("Invalid test-time adaptation budget")
        if self.optimiser not in {"adam", "sgd"}:
            raise ValueError("Unknown test-time optimiser")
        if self.max_executor_example_calls is not None and self.max_executor_example_calls < 1:
            raise ValueError("Executor budget must be positive")


@dataclass
class AdaptationResult:
    predictions: torch.Tensor
    costs: dict
    task_records: list[dict]


def _adapt(base, support_x, support_y, query_x, config, *, program=None, task_seeds=None):
    if support_x.ndim != 3 or support_y.shape != support_x.shape:
        raise ValueError("Supports must be B,S,T integer observations")
    if query_x.ndim not in (2, 3) or query_x.shape[0] != support_x.shape[0]:
        raise ValueError("Query inputs must be B,T or B,Q,T")
    batch, supports, _ = support_x.shape
    if supports < 1 or batch < 1:
        raise ValueError("At least one task and support required")
    queries = query_x[:, None] if query_x.ndim == 2 else query_x
    if program is not None:
        program = program.detached().validate(hard=program.channel == "discrete")
        if program.values.shape[0] != batch:
            raise ValueError("One frozen Program is required per task")
    seeds = (
        tuple(task_seeds)
        if task_seeds is not None
        else tuple(seed_for("test-time-training", config.seed, i) for i in range(batch))
    )
    if len(seeds) != batch:
        raise ValueError("Task seed count mismatch")
    predicted_calls = batch * (config.updates * supports + queries.shape[1])
    if (
        config.max_executor_example_calls is not None
        and predicted_calls > config.max_executor_example_calls
    ):
        raise ValueError("Requested adaptation exceeds executor example-call budget")
    before = module_hash(base)
    outputs, records = [], []
    started = time.perf_counter()
    devices = list(range(torch.cuda.device_count())) if support_x.is_cuda else []
    try:
        with torch.enable_grad(), FlopCounterMode(display=False) as counter:
            for index, seed in enumerate(seeds):
                # No task or published-test fold inherits another task's updates.
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed)
                    model = copy.deepcopy(base)
                    model.requires_grad_(True)
                    initial_hash = module_hash(model)
                    optimiser_cls = (
                        torch.optim.Adam if config.optimiser == "adam" else torch.optim.SGD
                    )
                    optimiser = optimiser_cls(model.parameters(), lr=config.learning_rate)
                    sx, sy = support_x[index : index + 1], support_y[index : index + 1]
                    code = program.index(slice(index, index + 1)) if program is not None else None
                    model.train()
                    support_losses = []
                    for _ in range(config.updates):
                        optimiser.zero_grad(set_to_none=True)
                        if code is None:
                            prediction = model(
                                sx.expand(supports, -1, -1), sy.expand(supports, -1, -1), sx[0]
                            )
                        else:
                            expanded = Program(
                                code.values.expand(supports, -1, -1),
                                code.mask.expand(supports, -1),
                                code.channel,
                            )
                            prediction = model(sx[0], expanded)
                        loss = torch.nn.functional.cross_entropy(
                            prediction.flatten(0, 1), sy[0].flatten(), ignore_index=config.pad_id
                        )
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Non-finite support adaptation loss")
                        loss.backward()
                        if config.gradient_clip:
                            torch.nn.utils.clip_grad_norm_(
                                model.parameters(), config.gradient_clip, error_if_nonfinite=True
                            )
                        optimiser.step()
                        support_losses.append(float(loss.detach()))
                    model.eval()
                    query_count = queries.shape[1]
                    with torch.no_grad():
                        if code is None:
                            prediction = model(
                                sx.expand(query_count, -1, -1),
                                sy.expand(query_count, -1, -1),
                                queries[index],
                            )
                        else:
                            expanded = Program(
                                code.values.expand(query_count, -1, -1),
                                code.mask.expand(query_count, -1),
                                code.channel,
                            )
                            prediction = model(queries[index], expanded)
                    outputs.append(prediction.detach())
                    records.append(
                        {
                            "task_index": index,
                            "seed": seed,
                            "updates": config.updates,
                            "initial_model_hash": initial_hash,
                            "adapted_model_hash": module_hash(model),
                            "support_loss": support_losses,
                            "support_examples": supports,
                            "executor_example_calls": config.updates * supports + query_count,
                            "query_targets_used": 0,
                            "optimiser_state_reset": True,
                        }
                    )
            flops = int(counter.get_total_flops())
    finally:
        if module_hash(base) != before:
            raise RuntimeError("Test-time adaptation mutated the shared base checkpoint")
    prediction = torch.stack(outputs)
    if query_x.ndim == 2:
        prediction = prediction[:, 0]
    return AdaptationResult(
        prediction,
        {
            "updates_per_task": config.updates,
            "tasks": batch,
            "optimiser": config.optimiser,
            "executor_example_calls": predicted_calls,
            "support_examples_seen": batch * supports * config.updates,
            "elapsed_seconds": time.perf_counter() - started,
            "flops": flops,
            "flops_basis": "PyTorch supported operators, including support backward and query prediction",
            "base_model_hash": before,
            "initialisation": "fresh copy of the same base checkpoint per task/fold",
            "objective": "support reconstruction; no query targets",
            "query_targets_used": 0,
        },
        records,
    )


def adapt_consumer(
    base_consumer, program, support_x, support_y, query_x, config, *, task_seeds=None
):
    """Fine-tune only an independent consumer copy, keeping the induced code fixed."""
    return _adapt(
        base_consumer, support_x, support_y, query_x, config, program=program, task_seeds=task_seeds
    )


def adapt_direct(base_model, support_x, support_y, query_x, config, *, task_seeds=None):
    """Raw-spec baseline; support reconstruction is conditioned on the full support set."""
    return _adapt(base_model, support_x, support_y, query_x, config, task_seeds=task_seeds)
