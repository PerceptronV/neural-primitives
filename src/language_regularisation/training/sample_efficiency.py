"""Nested evidence budgets distinguish sample efficiency from fixed-update learning."""

from dataclasses import replace

import torch

from language_regularisation.common.provenance import seed_for

from .acquisition import acquire


def nested_acquisition(
    producer,
    factory,
    adapter,
    fit,
    query,
    config,
    *,
    seed,
    budgets=(128, 512, 2048, 8192),
    passes=10,
    extra_queries=None,
):
    # Repeated specifications can expose the same task/input label in several
    # rows. Fix one representative per label before drawing the nested order.
    representatives = {}
    for index, example_id in enumerate(fit.example_ids):
        representatives.setdefault(example_id, index)
    indices = torch.tensor(list(representatives.values()), dtype=torch.long)
    if (
        not budgets
        or tuple(sorted(set(budgets))) != tuple(budgets)
        or min(budgets) < 1
        or max(budgets) > len(indices)
    ):
        raise ValueError("Nested budgets must be increasing available distinct example counts")
    if passes < 1:
        raise ValueError("Passes must be positive")
    rng = torch.Generator().manual_seed(seed_for("nested-records", seed))
    order = indices[torch.randperm(len(indices), generator=rng)]
    results = []
    for budget in budgets:
        if (passes * budget) % config.batch_size:
            raise ValueError(
                "Exact pass budget must divide batch size; change batch size rather than silently overrun"
            )
        subset = fit.subset(order[:budget])
        updates = passes * budget // config.batch_size
        points = tuple(sorted({0, updates // 4, updates // 2, updates}))
        settings = replace(config, updates=updates, checkpoints=points)
        result = acquire(
            producer,
            factory,
            adapter,
            subset,
            query,
            settings,
            seed=seed,
            extra_queries=extra_queries,
        )
        results.append(
            {
                "sample_budget": budget,
                "passes": passes,
                "curve": result.curve,
                "costs": result.costs,
            }
        )
    return results
