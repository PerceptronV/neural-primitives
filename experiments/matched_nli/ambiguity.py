"""Oracle diagnostic on development functions using the unmodified MLMP sampler.

For each seed reveal the native sampler RNG and the entire candidate population.
Even this oracle cannot distinguish functions sharing all three support pairs
and the query input. Count the best possible exact decision in each such class.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import sampler


def responses(args):
    source, seeds = args
    return [sampler().sample(source, random.Random(s)) for s in seeds]


def audit(data, output, part, draws):
    rows = [r for r in json.loads((data / "mlmp-programs.json").read_text()) if r["split"] == part]
    seeds = list(range(719201, 719201 + draws))
    counters = [defaultdict(Counter) for _ in seeds]
    failed = [0] * draws
    with ProcessPoolExecutor(12) as pool:
        for group in pool.map(responses, ((r["source"], seeds) for r in rows), chunksize=4):
            for j, pairs in enumerate(group):
                if len(pairs) != 4:
                    failed[j] += 1
                    continue
                p = [(bytes(x), bytes(y)) for x, y in pairs]
                for k, (qx, qy) in enumerate(p):
                    # Give the genie the fold, the ordered supports and input.
                    key = (k, tuple(p[:k] + p[k + 1 :]), qx)
                    counters[j][key][qy] += 1
    summaries = []
    for s, classes in zip(seeds, counters):
        n = sum(v.total() for v in classes.values())
        correct = sum(max(v.values()) for v in classes.values())
        summaries.append({"seed": s, "queries": n, "errors": n - correct, "optimal": correct / n})
    n = sum(v["queries"] for v in summaries)
    errors = sum(v["errors"] for v in summaries)
    result = {
        "population": part,
        "programs": len(rows),
        "seeds": seeds,
        "queries": n,
        "unavoidable": errors,
        "genie_accuracy": 1 - errors / n,
        "seed_se": float(np.std([v["optimal"] for v in summaries], ddof=1) / np.sqrt(draws)),
        "sampler_failures": failed,
        "per_seed": summaries,
    }
    output.write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k not in ("per_seed", "seeds", "sampler_failures")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--part", choices=("train", "dev"), default="dev")
    p.add_argument("--draws", type=int, default=32)
    a = p.parse_args()
    audit(a.data, a.output, a.part, a.draws)
