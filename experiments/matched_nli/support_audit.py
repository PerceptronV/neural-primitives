"""Compare native MLMP ambiguity over distinct sampler seeds and support budgets."""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .mlmp_data import MLMP


@lru_cache
def native(count):
    sys.path.insert(0, str(MLMP))
    from src.data.sampler import RuleIOSampler

    return RuleIOSampler(num_io_pairs=count)


@lru_cache
def population(path):
    return [r["source"] for r in json.loads(Path(path).read_text()) if r["split"] == "train"]


def oracle(job):
    path, seed, shots = job
    sampler = native(shots + 1)
    sources = population(path)
    # Use one randomly assigned query fold per seed to bound memory. All candidates
    # share the fold and RNG. Extra oracle information can only improve accuracy.
    k = random.Random(seed + 11939).randrange(shots + 1)
    groups = defaultdict(Counter)
    fail = 0
    for s in sources:
        pairs = sampler.sample(s, random.Random(seed))
        if len(pairs) != shots + 1:
            fail += 1
            continue
        qx, qy = pairs[k]
        support = tuple((bytes(x), bytes(y)) for j, (x, y) in enumerate(pairs) if j != k)
        groups[support, bytes(qx)][bytes(qy)] += 1
    total = sum(c.total() for c in groups.values())
    wrong = sum(c.total() - max(c.values()) for c in groups.values())
    return {
        "seed": seed,
        "shots": shots,
        "fold": k,
        "queries": total,
        "errors": wrong,
        "failures": fail,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("programs")
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", type=int, default=96)
    p.add_argument("--start", type=int, default=874001)
    p.add_argument("--shots", type=int, nargs="+", default=[3, 7, 11])
    a = p.parse_args()
    with ProcessPoolExecutor(12) as pool, a.output.open("x", buffering=1) as f:
        for row in pool.map(
            oracle, [(a.programs, i, s) for i in range(a.start, a.start + a.seeds) for s in a.shots]
        ):
            f.write(json.dumps(row) + "\n")
    rows = [json.loads(s) for s in a.output.read_text().splitlines()]
    for s in a.shots:
        scores = [1 - r["errors"] / r["queries"] for r in rows if r["shots"] == s]
        print(s, np.mean(scores), np.std(scores, ddof=1) / np.sqrt(len(scores)), flush=True)
