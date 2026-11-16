"""Validation-only program/state projections for frozen or continued NLI models."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash
from language_regularisation.models.symbolic.shared.channel import (
    check_observations,
    validate_program,
)

CONDITIONS = {
    "soft_program_soft_state": (False, False),
    "hard_program_soft_state": (True, False),
    "soft_program_hard_state": (False, True),
    "hard_program_hard_state": (True, True),
}


def project(values):
    return F.one_hot(values.argmax(-1), values.shape[-1]).to(values)


def execute(interpreter, query_x, program, *, hard_states=False, trace=False):
    """Project AFTER candidate/skip mixing; no STE and no training behaviour change."""
    if interpreter.training:
        raise ValueError("Validation execution requires an eval-mode interpreter")
    if not hard_states and not trace:
        return interpreter(query_x, program)
    if interpreter.config.categorical_state != "soft":
        raise ValueError("Expected the original soft categorical interpreter")
    check_observations(query_x, interpreter.config, 2)
    validate_program(program, interpreter.config, query_x.shape[0])
    state = F.one_hot(query_x, interpreter.config.observation_vocab).to(interpreter.embedding)
    states = [state] if trace else None
    for step in range(program.values.shape[1]):
        hidden = interpreter.positions(state @ interpreter.embedding)
        control = interpreter.control(program.values[:, step])[:, None, :]
        for layer in interpreter.transition:
            hidden = layer(hidden, memory=control)
        logits = interpreter.readout(hidden)
        candidate = (logits / interpreter.config.temperature).softmax(-1)
        skip = interpreter.control.skip_probability(program.values[:, step])[:, None, None]
        updated = skip * state + (1 - skip) * candidate
        state = torch.where(program.mask[:, step, None, None], updated, state)
        if hard_states:
            state = project(state)
        if trace:
            states.append(state)
    output = state.clamp_min(1e-9).log()
    return (output, states) if trace else output


@torch.no_grad()
def evaluate_all(generator, interpreter, arrays, batch_size, device, *, output=None):
    """All four validation conditions on identical support/query pairs, without noise."""
    generator.eval()
    interpreter.eval()
    before = (module_hash(generator), module_hash(interpreter))
    values = []
    for start in range(0, len(arrays["x"]), batch_size):
        sx = arrays["x"][start : start + batch_size, :3].to(device).long() + 1
        sy = arrays["y"][start : start + batch_size, :3].to(device).long() + 1
        values.append(generator(sx, sy).values.cpu())
    values = torch.cat(values)
    results = {}
    for name, (hard_program, hard_states) in CONDITIONS.items():
        correct_count, token_count, query_count, nll_sum = 0, 0, 0, 0.0
        saved_predictions, saved_correct = [], []
        for start in range(0, len(values), batch_size):
            x = arrays["x"][start : start + batch_size, 3:].to(device).long() + 1
            y = arrays["y"][start : start + batch_size, 3:].to(device).long() + 1
            b, queries, length = x.shape
            v = values[start : start + b].to(device).repeat_interleave(queries, 0)
            if hard_program:
                v = project(v)
            program = Program(
                v,
                torch.ones(v.shape[:2], dtype=torch.bool, device=device),
                generator.config.channel,
            )
            logits = execute(interpreter, x.reshape(-1, length), program, hard_states=hard_states)
            prediction = logits.argmax(-1).reshape(b, queries, length)
            matches = prediction.eq(y)
            exact = matches.all(-1)
            correct_count += int(exact.sum())
            token_count += int(matches.sum())
            query_count += b * queries
            if not hard_states:
                nll_sum += float(F.cross_entropy(logits.flatten(0, 1), y.reshape(-1))) * b * queries
            saved_predictions.append(prediction.cpu().numpy().astype(np.uint8))
            saved_correct.append(exact.cpu().numpy())
        results[name] = {
            "correct": correct_count,
            "queries": query_count,
            "exact_accuracy": correct_count / query_count,
            "token_accuracy": token_count / (query_count * arrays["y"].shape[-1]),
            "episodes": len(values),
            "loss": None if hard_states else nll_sum / query_count,
            "loss_note": "No calibrated NLL after deterministic one-hot state projection"
            if hard_states
            else "Mean NLL per output position",
            "program_hardened": hard_program,
            "states_hardened": hard_states,
            "gumbel_noise": False,
        }
        if output:
            prefix = Path(output)
            prefix.parent.mkdir(parents=True, exist_ok=True)
            prediction = np.concatenate(saved_predictions)
            matches = np.concatenate(saved_correct)
            expected = arrays["y"][:, 3:].cpu().numpy().astype(np.int16) + 1
            assert np.array_equal(np.all(prediction == expected, -1), matches)
            np.savez_compressed(
                prefix.parent / f"{prefix.name}-{name}.npz",
                predictions=prediction,
                correct=matches,
                ordered_episode_indices=np.arange(len(values)),
            )
    entropy = -(values * values.clamp_min(1e-38).log()).sum(-1) / math.log(2)
    report = {
        "conditions": results,
        "generator_temperature": generator.config.temperature,
        "interpreter_temperature": interpreter.config.temperature,
        "program_mean_max_probability": float(values.max(-1).values.mean()),
        "program_entropy_bits_by_slot": entropy.mean(0).tolist(),
        "hard_state_projection": "argmax one-hot after each complete candidate/skip mixture, including final state",
    }
    if before != (module_hash(generator), module_hash(interpreter)):
        raise RuntimeError("Validation changed model weights")
    return report
