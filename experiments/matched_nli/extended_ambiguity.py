"""Measure exact transcript collisions with extra native, query-excluded supports.

The evaluator observes shared sampler seeds. Groups are refined by actual
ordered bytes at each budget. Resolving a group cannot create a later collision.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .data import sampler
from .heldout_ambiguity import sources


def encode(pairs):
    return tuple((bytes(x), bytes(y)) for x, y in pairs)


def prefix(state, native, source, budget, cap):
    rng, seen, pairs, draws = state
    while len(pairs) < budget and draws < cap:
        draws += 1
        for x, y in encode(native.sample(source, rng)):
            if x not in seen:
                seen.add(x)
                pairs.append((x, y))
    state[3] = draws
    return tuple(pairs[:budget])


def one(job):
    path, seed, budgets = job
    programs = sources(path)
    native = sampler()
    groups = defaultdict(list)
    quartets = {}
    for i, (_, source) in enumerate(programs):
        q = encode(native.sample(source, random.Random(seed)))
        if len(q) != 4:
            continue
        quartets[i] = q
        for j, (x, y) in enumerate(q):
            groups[j, q[:j] + q[j + 1 :], x].append((i, y))
    groups = [g for g in groups.values() if len({y for _, y in g}) > 1]
    states = {}
    errors = {}
    for b in budgets:
        streams = {}
        remaining = []
        for group in groups:
            sub = defaultdict(list)
            for i, y in group:
                if i not in streams:
                    if i not in states:
                        states[i] = [
                            random.Random(270001 + seed),
                            {x for x, _ in quartets[i]},
                            [],
                            0,
                        ]
                    streams[i] = prefix(states[i], native, programs[i][1], b - 3, 2 * (b - 3))
                sub[streams[i]].append((i, y))
            remaining.extend(s for s in sub.values() if len({y for _, y in s}) > 1)
        groups = remaining
        errors[b] = sum(len(g) - max(Counter(y for _, y in g).values()) for g in groups)
    return {
        "seed": seed,
        "total": 4 * len(quartets),
        "failed_draws": len(programs) - len(quartets),
        "unavoidable": errors,
    }


def run(path, out, start, count, budgets, workers):
    if sorted(set(budgets)) != budgets or min(budgets) < 3:
        raise ValueError("Increasing budgets required")
    out.mkdir(exist_ok=False)
    results = []
    with ProcessPoolExecutor(workers) as pool, (out / "seeds.jsonl").open("x", buffering=1) as f:
        for r in pool.map(one, [(str(path), s, budgets) for s in range(start, start + count)]):
            results.append(r)
            f.write(json.dumps(r) + "\n")
            print(r, flush=True)
    total = sum(r["total"] for r in results)
    summary = {
        "queries": total,
        "failed_draws": sum(r["failed_draws"] for r in results),
        "budgets": {},
    }
    for b in budgets:
        errors = sum(r["unavoidable"][b] for r in results)
        summary["budgets"][b] = {"errors": errors, "ceiling": 1 - errors / total}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=881031)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--budgets", type=int, nargs="+", default=[3, 35, 259, 1027])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    run(a.sources, a.out, a.start, a.count, a.budgets, a.workers)
