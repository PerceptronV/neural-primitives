"""Opt-in image/code consistency for the discrete object-selection experiment."""

import math

import torch
from torch.nn import functional as F


def cycle_cross_entropy(candidate_logits, goal_tokens, selection_logits=None, target=None):
    """Mean token CE, then expected candidate loss or the known-correct candidate.

    Goal targets are detached. Expected selection weights remain differentiable;
    token probabilities come from normalised scores, never hard one-hot outputs.
    """
    if (
        candidate_logits.ndim != 4
        or goal_tokens.shape != candidate_logits.shape[:1] + candidate_logits.shape[2:]
    ):
        raise ValueError("Expected candidate B,N,L,V scores and goal B,L,V tokens")
    if (selection_logits is None) == (target is None):
        raise ValueError("Supply either selection scores or correct candidate indices")
    per_candidate = (
        -(goal_tokens.detach()[:, None] * candidate_logits.log_softmax(-1)).sum(-1).mean(-1)
    )
    if selection_logits is not None:
        if selection_logits.shape != candidate_logits.shape[:2]:
            raise ValueError("Selection score dimensions differ")
        return (selection_logits.softmax(-1) * per_candidate).sum(-1).mean()
    if target.shape != candidate_logits.shape[:1]:
        raise ValueError("One target index per board required")
    return per_candidate.gather(1, target[:, None]).mean()


class CycleObjective:
    """Selection CE plus a fixed-weight expected or correct-target token CE."""

    def __init__(self, mode, weight):
        if mode not in {"expected", "correct"}:
            raise ValueError("Unknown cycle objective")
        if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Cycle weight must be finite and positive")
        self.mode, self.weight = mode, weight
        self.last = None

    def components(self, producer, program, prediction, batch):
        if (
            producer.condition != "learned"
            or producer.estimator != "softmax"
            or producer.exploration_scale
        ):
            raise ValueError("Cycle experiment requires deterministic hard softmax messages")
        b, n = batch["candidates"].shape[:2]
        if self.mode == "correct":
            images = batch["candidates"][torch.arange(b, device=prediction.device), batch["target"]]
            logits = producer.score_transform(
                producer.head(producer.vision(images)).reshape(b, producer.slots, producer.alphabet)
            )[:, None]
            cycle = cycle_cross_entropy(
                logits, program.values, target=torch.zeros_like(batch["target"])
            )
        else:
            logits = producer.score_transform(
                producer.head(producer.vision(batch["candidates"].flatten(0, 1))).reshape(
                    b * n, producer.slots, producer.alphabet
                )
            ).reshape(b, n, producer.slots, producer.alphabet)
            cycle = cycle_cross_entropy(logits, program.values, selection_logits=prediction)
        task = F.cross_entropy(prediction, batch["target"])
        return task, cycle

    def __call__(self, producer, program, prediction, batch):
        task, cycle = self.components(producer, program, prediction, batch)
        self.last = {
            "task_loss": float(task.detach()),
            "cycle_loss_mean_token": float(cycle.detach()),
            "weighted_cycle_loss": self.weight * float(cycle.detach()),
        }
        return task + self.weight * cycle
