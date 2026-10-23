"""Functional optimisers retain the producer's effect on learning gradients."""

import torch


def clip_gradients(grads, limit):
    if not limit:
        return grads
    squared = sum(g.square().sum() for g in grads.values())
    norm = squared.clamp_min(1e-30).sqrt()
    scale = torch.clamp(limit / (norm + 1e-6), max=1.0)
    return {k: g * scale for k, g in grads.items()}


def differentiable_adam_step(params, grads, state=None, *, lr=2e-4, betas=(0.9, 0.999), eps=1e-8):
    if state is None:
        state = {
            "step": 0,
            "m": {k: torch.zeros_like(p) for k, p in params.items()},
            "v": {k: torch.zeros_like(p) for k, p in params.items()},
        }
    step = state["step"] + 1
    b1, b2 = betas
    m = {k: b1 * state["m"][k] + (1 - b1) * grads[k] for k in params}
    v = {k: b2 * state["v"][k] + (1 - b2) * grads[k].square() for k in params}
    # eps outside sqrt matches torch.optim.Adam. Positive epsilon within zero
    # derivative branch avoids undefined higher-order sqrt gradients for unused weights.
    updated = {}
    for k, p in params.items():
        variance = v[k] / (1 - b2**step)
        safe_sqrt = torch.where(
            variance > 0, variance.clamp_min(1e-30).sqrt(), torch.zeros_like(variance)
        )
        updated[k] = p - lr * (m[k] / (1 - b1**step)) / (safe_sqrt + eps)
    return updated, {"step": step, "m": m, "v": v}
