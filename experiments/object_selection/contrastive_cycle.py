"""Constant-weight expected cycle plus within-board code discrimination."""

import math

from torch.nn import functional as F

from .cycle_gradient_clip import GradientClippedCycleObjective


def contrastive_cycle_components(
    candidate_logits, goal_tokens, selection_logits, target, temperature
):
    """Detached goal tokens; differentiable candidate scores and selection weights.

    The positive term is the original expected mean-token CE. The contrastive
    term is candidate-index CE on negative token distances, using the same
    training target as the selection task. It does not prescribe factor labels.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Positive finite contrastive temperature required")
    if candidate_logits.ndim != 4 or candidate_logits.shape[1] < 2:
        raise ValueError("Expected B,N,L,V scores with at least two candidates")
    if goal_tokens.shape != candidate_logits.shape[:1] + candidate_logits.shape[2:]:
        raise ValueError("Goal tokens must have shape B,L,V")
    if (
        selection_logits.shape != candidate_logits.shape[:2]
        or target.shape != candidate_logits.shape[:1]
    ):
        raise ValueError("Selection scores and target indices must match boards")
    distances = -(goal_tokens.detach()[:, None] * candidate_logits.log_softmax(-1)).sum(-1).mean(-1)
    positive = (selection_logits.softmax(-1) * distances).sum(-1).mean()
    contrastive = F.cross_entropy(-distances / temperature, target)
    return positive, contrastive


class ContrastiveCycleObjective(GradientClippedCycleObjective):
    """Fixed scalar coefficients; jointly clip the positive/negative auxiliary gradient."""

    def __init__(self, weight, temperature, producer, consumer, ratio):
        # initial_fraction=1 makes the inherited schedule exactly constant.
        super().__init__("expected", weight, 2, 1.0, producer, consumer, ratio)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Positive finite contrastive temperature required")
        self.temperature = temperature
        self._parts = None

    def components(self, producer, program, prediction, batch):
        if (
            producer.condition != "learned"
            or producer.estimator != "softmax"
            or producer.exploration_scale
        ):
            raise ValueError("Contrastive cycle requires deterministic hard softmax messages")
        b, n = batch["candidates"].shape[:2]
        logits = producer.score_transform(
            producer.head(producer.vision(batch["candidates"].flatten(0, 1))).reshape(
                b * n, producer.slots, producer.alphabet
            )
        ).reshape(b, n, producer.slots, producer.alphabet)
        positive, contrastive = contrastive_cycle_components(
            logits, program.values, prediction, batch["target"], self.temperature
        )
        task = F.cross_entropy(prediction, batch["target"])
        values = task, positive + contrastive
        if self._capture:
            self._training_losses = values
            self._parts = {
                "expected_cycle_loss_mean_token": float(positive.detach()),
                "contrastive_loss": float(contrastive.detach()),
                "auxiliary_loss": float((positive + contrastive).detach()),
                "contrastive_weight": self.weight,
                "contrastive_temperature": self.temperature,
                "auxiliary_definition": "expected mean-token CE plus candidate-index contrastive CE",
            }
        return values

    def __call__(self, *args):
        loss = super().__call__(*args)
        self.last.update(self._parts)
        self.history[-1].update(self._parts)
        self._parts = None
        return loss


class DelayedContrastiveCycleObjective(ContrastiveCycleObjective):
    """Task-only updates through delay_updates, then constant auxiliary weights.

    The inactive phase uses ordinary task backward and performs no auxiliary
    candidate encoding. Optimiser, sampler and learning rate continue unchanged.
    Diagnostic calls do not advance the schedule.
    """

    def __init__(self, weight, temperature, producer, consumer, ratio, delay_updates):
        if type(delay_updates) is not int or delay_updates < 1:
            raise ValueError("Positive integer task-only delay required")
        super().__init__(weight, temperature, producer, consumer, ratio)
        self.delay_updates = delay_updates
        self.weight = 0.0
        self._inactive_loss = None

    def components(self, producer, program, prediction, batch):
        if self.completed <= self.delay_updates and not self._capture:
            task = F.cross_entropy(prediction, batch["target"])
            return task, task * 0
        return super().components(producer, program, prediction, batch)

    def __call__(self, producer, program, prediction, batch):
        if self.completed >= self.delay_updates:
            loss = super().__call__(producer, program, prediction, batch)
            self.last.update(auxiliary_active=True, delay_updates=self.delay_updates)
            self.history[-1].update(self.last)
            return loss
        self.completed += 1
        task = F.cross_entropy(prediction, batch["target"])
        self._inactive_loss = task
        self.last = {
            "additional_update": self.completed,
            "task_loss": float(task.detach()),
            "cycle_weight": 0.0,
            "contrastive_weight": 0.0,
            "weighted_cycle_loss": 0.0,
            "weighted_cycle_to_task_ratio": 0.0,
            "cycle_loss_mean_token": None,
            "expected_cycle_loss_mean_token": None,
            "contrastive_loss": None,
            "auxiliary_loss": None,
            "cycle_gradient_clipping": None,
            "auxiliary_active": False,
            "delay_updates": self.delay_updates,
            "auxiliary_definition": "Inactive: auxiliary losses not evaluated",
        }
        self.history.append(dict(self.last))
        return task

    def backward(self, loss):
        if self._inactive_loss is not None:
            if loss is not self._inactive_loss:
                raise ValueError("Backward must follow this objective's current forward call")
            loss.backward()
            self._inactive_loss = None
            return
        super().backward(loss)


class RampedContrastiveCycleObjective(ContrastiveCycleObjective):
    """Ramp both auxiliary coefficients together without inherited training."""

    def __init__(
        self, weight, temperature, producer, consumer, ratio, ramp_updates, initial_fraction
    ):
        from .warm_cycle import ramp_weight

        ramp_weight(1, weight, ramp_updates)
        if not math.isfinite(initial_fraction) or not 0 < initial_fraction <= 1:
            raise ValueError("Positive initial fraction in (0, 1] required")
        super().__init__(weight, temperature, producer, consumer, ratio)
        self.ramp_updates = ramp_updates
        self.initial_fraction = initial_fraction
        self.weight = weight * initial_fraction
