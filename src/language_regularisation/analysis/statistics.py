"""Paired hierarchical uncertainty, with consumers nested in generator runs."""

from __future__ import annotations

import numpy as np


def paired_hierarchical_interval(left, right, *, seed=0, resamples=2000, level=0.95):
    """Mappings generator_seed -> {consumer_seed: scalar}; failures must be scored."""
    if set(left) != set(right) or len(left) < 2:
        raise ValueError("At least two paired independent generator runs are required")
    keys = sorted(left)
    differences = []
    for key in keys:
        if set(left[key]) != set(right[key]) or not left[key]:
            raise ValueError("Consumer replicates must be paired within generators")
        values = np.array([left[key][s] - right[key][s] for s in sorted(left[key])], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Missing or failed runs may not be silently dropped")
        differences.append(values)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(resamples):
        picked = rng.integers(len(keys), size=len(keys))
        samples.append(
            np.mean(
                [
                    rng.choice(differences[g], size=len(differences[g]), replace=True).mean()
                    for g in picked
                ]
            )
        )
    alpha = (1 - level) / 2
    return {
        "difference": float(np.mean([x.mean() for x in differences])),
        "lower": float(np.quantile(samples, alpha)),
        "upper": float(np.quantile(samples, 1 - alpha)),
        "generators": len(keys),
        "consumers_per_generator": [len(x) for x in differences],
        "method": "paired hierarchical bootstrap",
        "bootstrap_seed": seed,
        "resamples": resamples,
    }


def time_to_threshold(curve, threshold, metric="exact_accuracy"):
    if not curve:
        raise ValueError("Empty learning curve")
    for row in curve:
        if row[metric] >= threshold:
            return {"updates": row["updates"], "event": True, "threshold": threshold}
    return {"updates": curve[-1]["updates"], "event": False, "threshold": threshold}


def learning_curve_area(curve, metric="exact_accuracy", axis="updates"):
    x = np.array([r[axis] for r in curve], float)
    y = np.array([r[metric] for r in curve], float)
    if len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("Strictly increasing curve axis required")
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))


def paired_generator_consumer_task_interval(left, right, *, seed=0, resamples=2000, level=0.95):
    """Mappings (generator,consumer,task)->score; tasks are resampled jointly across consumers."""
    if set(left) != set(right) or not left:
        raise ValueError("All generator/consumer/task cells must be paired")
    generators = sorted({g for g, c, t in left})
    if len(generators) < 2:
        raise ValueError("Independent generator replication is required")
    groups = {}
    for generator in generators:
        consumers = sorted({c for g, c, t in left if g == generator})
        tasks = sorted({t for g, c, t in left if g == generator})
        if any((generator, c, t) not in left for c in consumers for t in tasks):
            raise ValueError("Incomplete consumer/task grid; failures may not be dropped")
        values = np.array(
            [[left[generator, c, t] - right[generator, c, t] for t in tasks] for c in consumers]
        )
        if not np.isfinite(values).all():
            raise ValueError("Non-finite or omitted outcomes")
        groups[generator] = values
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        scores = []
        for generator in rng.choice(generators, size=len(generators), replace=True):
            values = groups[generator]
            consumers = rng.integers(values.shape[0], size=values.shape[0])
            tasks = rng.integers(values.shape[1], size=values.shape[1])
            scores.append(values[np.ix_(consumers, tasks)].mean())
        draws.append(np.mean(scores))
    alpha = (1 - level) / 2
    return {
        "difference": float(np.mean([x.mean() for x in groups.values()])),
        "lower": float(np.quantile(draws, alpha)),
        "upper": float(np.quantile(draws, 1 - alpha)),
        "generators": len(generators),
        "method": "paired generator bootstrap with nested consumers and shared resampled tasks",
        "bootstrap_seed": seed,
        "resamples": resamples,
    }
