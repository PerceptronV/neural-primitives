"""Repeated greedy covers with exact target-degree balancing."""

import random
from collections import Counter
from itertools import combinations

from language_regularisation.common.provenance import seed_for


def balance_cover(blocks, pool, targets, k, seed):
    """Add complete boards until every allowed target occurs equally often."""
    pool, targets = tuple(sorted(pool)), set(targets)
    blocks = list(blocks)
    usage = Counter(v for block in blocks for v in block)
    pairs = Counter(p for block in blocks for p in combinations(block, 2))
    order = list(pool)
    random.Random(seed).shuffle(order)
    rank = {v: i for i, v in enumerate(order)}
    level = max(usage[t] for t in targets)
    if targets == set(pool):
        total = sum(usage.values())
        while True:
            remaining = len(targets) * level - total
            boards = remaining // k
            # These are the degree feasibility conditions for complete k-sets.
            if remaining % k == 0 and max(level - usage[t] for t in targets) <= boards:
                break
            level += 1
    deficits = {t: level - usage[t] for t in targets}
    added = 0
    while any(deficits.values()):
        selected = []
        for _ in range(min(k, sum(d > 0 for d in deficits.values()))):
            choices = [t for t in targets if deficits[t] and t not in selected]
            t = min(
                choices,
                key=lambda v: (
                    -deficits[v],
                    sum(pairs[tuple(sorted((v, u)))] for u in selected),
                    rank[v],
                ),
            )
            selected.append(t)
        # OOD may add only underrepresented held-out targets, filling the rest
        # from ID distractors. ID balancing always selects exactly k targets.
        while len(selected) < k:
            choices = [v for v in pool if v not in targets and v not in selected]
            if not choices:
                raise RuntimeError("Infeasible complete-board balancing")
            v = min(
                choices,
                key=lambda v: (
                    sum(pairs[tuple(sorted((v, u)))] for u in selected),
                    usage[v],
                    rank[v],
                ),
            )
            selected.append(v)
        block = tuple(sorted(selected))
        for t in set(block) & targets:
            deficits[t] -= 1
        usage.update(block)
        pairs.update(combinations(block, 2))
        blocks.append(block)
        added += 1
    assert len({usage[t] for t in targets}) == 1
    return blocks, {"added_blocks": added, "target_occurrences_per_cover": level}


def repeated_balanced_cover(pool, targets, k, seed, restarts=16):
    from .pair_cover import greedy_cover, required_pairs

    if type(restarts) is not int or restarts < 1:
        raise ValueError("greedy_restarts must be a positive integer")
    required = required_pairs(pool, targets)
    trials, best, best_key = [], None, None
    for attempt in range(restarts):
        trial_seed = seed_for("balanced-pair-cover-restart", seed, attempt)
        original = greedy_cover(pool, targets, k, trial_seed)
        blocks, balance = balance_cover(original, pool, targets, k, trial_seed)
        pairs = Counter(p for b in blocks for p in combinations(b, 2) if p in required)
        assert set(pairs) == required
        target_labels = sum(len(set(b) & set(targets)) for b in blocks)
        # Balanced target counts are mandatory. Among feasible constructions,
        # minimise records first, then board count and repeated-pair concentration.
        key = (target_labels, len(blocks), max(pairs.values()), sum(n * n for n in pairs.values()))
        trials.append(
            {
                "attempt": attempt,
                "seed": trial_seed,
                "initial_blocks": len(original),
                "final_blocks": len(blocks),
                "selection_key": list(key),
                **balance,
            }
        )
        if best_key is None or key < best_key:
            best, best_key, chosen = blocks, key, attempt
    return best, {"selected_attempt": chosen, "trials": trials}
