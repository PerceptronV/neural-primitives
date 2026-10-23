"""Closed-loop tests with frozen goal, declared cadence and optional temporal averaging."""

import numpy as np
import torch

from language_regularisation.common.provenance import frozen_values, module_hash


def _rgb(value, device):
    return (
        torch.as_tensor(np.array(value, copy=True), device=device).permute(2, 0, 1).float()[None]
        / 255
    )


def evaluate_policy(
    world,
    producer,
    consumer,
    normalisation,
    exemplar,
    execution_steps=None,
    device="cpu",
    oracle_factors=None,
    temporal_decay=None,
):
    execution_steps, temporal_decay = execution_settings(consumer, execution_steps, temporal_decay)
    if not 1 <= execution_steps <= consumer.horizon:
        raise ValueError("Execution window must fit prediction horizon")
    modes = {m: m.training for m in consumer.modules()}
    consumer_before = module_hash(consumer)
    producer.to(device)
    consumer.to(device)
    consumer.eval()
    try:
        with frozen_values(producer, detach=True):
            evidence = (
                _rgb(exemplar, device)
                if oracle_factors is None
                else torch.tensor([oracle_factors], device=device, dtype=torch.long)
            )
            program = producer(evidence).detached()
            program.validate()
            code = program.ids.cpu().tolist() if program.channel == "discrete" else None
            ensemble = (
                TemporalEnsembler(consumer.horizon, temporal_decay)
                if temporal_decay is not None
                else None
            )
            observation = world.observe()
            while world.steps < world.config.max_steps:
                state = torch.tensor(
                    normalisation.normalise_state(observation["state"]),
                    device=device,
                    dtype=torch.float32,
                )[None]
                prediction = (
                    consumer(_rgb(observation["scene"], device), state, program)[0].cpu().numpy()
                )
                commands = normalisation.denormalise_actions(prediction)
                if ensemble is not None:
                    commands = ensemble.push(commands)[None]
                for command in commands[:execution_steps]:
                    observation, status = world.step(command)
                    if status["success"] or status["terminated"]:
                        break
                if status["success"] or status["terminated"]:
                    break
        return {
            **world.evaluate_status(),
            "code": code,
            "category": world.scene.target.tuple,
            "family_id": world.scene.family_id,
            "split": world.scene.split,
            "execution_steps": execution_steps,
            "temporal_decay": temporal_decay,
            "grasp_failure_after_correct_selection": bool(
                world.selected_target and not status["success"]
            ),
            "provenance": world.provenance(),
        }
    finally:
        for module, mode in modes.items():
            module.training = mode
        if module_hash(consumer) != consumer_before:
            raise RuntimeError("Consumer mutated during physical evaluation")


def execution_settings(consumer, execution_steps=None, temporal_decay=None):
    settings = getattr(consumer, "execution", {})
    steps = settings.get("execution_steps", 5) if execution_steps is None else execution_steps
    decay = settings.get("temporal_decay") if temporal_decay is None else temporal_decay
    if decay is not None and (not np.isfinite(decay) or decay < 0 or steps != 1):
        raise ValueError(
            "Temporal aggregation requires finite nonnegative decay and one-step execution"
        )
    return steps, decay


class TemporalEnsembler:
    """Average predictions for the same current endpoint, never different future times."""

    def __init__(self, horizon, decay):
        self.horizon, self.decay = horizon, decay
        self.history = []

    def push(self, commands):
        if commands.shape != (self.horizon, 7):
            raise ValueError("Unexpected action chunk shape")
        self.history.append(np.array(commands, copy=True))
        self.history = self.history[-self.horizon :]
        values = np.stack([chunk[age] for age, chunk in enumerate(reversed(self.history))])
        weights = np.exp(-self.decay * np.arange(len(values), dtype=values.dtype))
        return (values * weights[:, None]).sum(0) / weights.sum()
