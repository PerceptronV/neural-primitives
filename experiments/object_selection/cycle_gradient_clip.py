"""First-order, per-module auxiliary-gradient clipping for cycle training."""

import math

import torch

from .warm_cycle import RampedCycleObjective


def assign_cycle_clipped_gradients(task, weighted_cycle, groups, ratio):
    """Add task gradients unchanged to separately norm-clipped cycle gradients.

    This is an explicit first-order update rule, not a differentiable meta-update.
    The ordinary optimiser may subsequently clip the combined global gradient.
    """
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Positive finite auxiliary/task gradient ratio required")
    parameters = [p for group in groups.values() for p in group]
    if not parameters or len({id(p) for p in parameters}) != len(parameters):
        raise ValueError("Nonempty, disjoint parameter groups required")
    task_gradients = torch.autograd.grad(task, parameters, retain_graph=True, allow_unused=True)
    cycle_gradients = torch.autograd.grad(weighted_cycle, parameters, allow_unused=True)
    offset, diagnostics = 0, {}
    for name, group in groups.items():
        tg = task_gradients[offset : offset + len(group)]
        cg = cycle_gradients[offset : offset + len(group)]
        def norm(gradients):
            squares = [g.double().square().sum() for g in gradients if g is not None]
            return float(torch.stack(squares).sum().sqrt()) if squares else 0.0

        task_norm, cycle_norm = norm(tg), norm(cg)
        if not math.isfinite(task_norm) or not math.isfinite(cycle_norm):
            raise FloatingPointError("Non-finite task or cycle gradient")
        limit = ratio * task_norm
        scale = min(1.0, limit / cycle_norm) if cycle_norm else 1.0
        for parameter, main, auxiliary in zip(group, tg, cg):
            if main is None and auxiliary is None:
                parameter.grad = None
                continue
            value = torch.zeros_like(parameter) if main is None else main.detach()
            if auxiliary is not None:
                value = value + scale * auxiliary.detach()
            parameter.grad = value
        diagnostics[name] = {
            "task_gradient_l2": task_norm,
            "weighted_cycle_gradient_l2_before_clip": cycle_norm,
            "cycle_gradient_limit_l2": limit,
            "cycle_gradient_scale": scale,
            "weighted_cycle_gradient_l2_after_clip": cycle_norm * scale,
        }
        offset += len(group)
    return diagnostics


class GradientClippedCycleObjective(RampedCycleObjective):
    """Same scalar loss/ramp; separately clipped auxiliary gradients at backward."""

    def __init__(self, mode, maximum, ramp_updates, initial_fraction, producer, consumer, ratio):
        super().__init__(mode, maximum, ramp_updates, initial_fraction)
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("Positive finite auxiliary/task gradient ratio required")
        self.groups = {
            "encoder": list(producer.parameters()),
            "decoder": list(consumer.parameters()),
        }
        self.ratio = ratio
        self._capture = False
        self._training_losses = None
        self._returned_loss = None

    def components(self, *args):
        values = super().components(*args)
        if self._capture:
            self._training_losses = values
        return values

    def __call__(self, *args):
        self._capture = True
        try:
            self._returned_loss = super().__call__(*args)
        finally:
            self._capture = False
        return self._returned_loss

    def backward(self, loss):
        if loss is not self._returned_loss or self._training_losses is None:
            raise ValueError("Backward must follow this objective's current forward call")
        task, cycle = self._training_losses
        diagnostics = assign_cycle_clipped_gradients(
            task, self.weight * cycle, self.groups, self.ratio
        )
        self.last["cycle_gradient_clipping"] = diagnostics
        self.history[-1].update(self.last)
        self._training_losses = self._returned_loss = None
