"""Construct extra labelled supports without changing the four original query pairs.

All native draws, rejections, and exhausted budgets are accounted for. Inputs
matching any original query, or already accepted extra input, cannot enter the pool.
"""

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import pack, sampler
from .probes import reference


def extend(job):
    domain, idx, row, episode, quartet, budget = job
    seen = {bytes(x[x < 256].astype(np.uint8)) for x in quartet[:, 0]}
    seed = int(np.random.SeedSequence([908011, idx, episode]).generate_state(1)[0])
    nr = np.random.default_rng(seed)
    pr = random.Random(seed)
    extra = []
    dups = 0
    calls = 0
    short = 0
    while len(extra) < budget and calls < budget * 2:
        calls += 1
        if domain == "brainfuck":
            x = nr.integers(256, size=(4, 16), dtype=np.uint8)
            pairs = zip(x, reference(domain, row, x))
        else:
            pairs = sampler().sample(row["source"], pr)
            if len(pairs) < 4:
                short += 1
        for x, y in pairs:
            key = bytes(x)
            if key in seen:
                dups += 1
                continue
            seen.add(key)
            extra.append([pack(x), pack(y)])
            if len(extra) == budget:
                break
    payload = np.full((budget, 2, 33), 257, np.int16)
    if extra:
        payload[: len(extra)] = extra
    return idx, payload, len(extra), [calls, short, dups]


def select_programs(ids, size, seed, exclude_primary):
    original = np.unique(ids)
    if exclude_primary:
        primary = np.random.default_rng(490008).choice(original, 128, replace=False)
        original = np.setdiff1d(original, primary)
    return np.random.default_rng(seed).choice(original, size, replace=False)


def generate(data, out, budget, size=128, seed=490008, exclude_primary=False):
    out.mkdir(exist_ok=False)
    for domain in ("brainfuck", "mlmp"):
        rows = json.loads((data / f"{domain}-programs.json").read_text())
        arr = np.load(data / f"{domain}-dev.npy", mmap_mode="r")
        ids = np.load(data / f"{domain}-dev-ids.npy")
        selected = select_programs(ids, size, seed, exclude_primary)
        jobs = [
            (domain, int(k), rows[k], 0, arr[np.flatnonzero(ids == k)[0]], budget) for k in selected
        ]
        with ProcessPoolExecutor(12) as pool:
            result = list(pool.map(extend, jobs, chunksize=2))
        descr = [
            {
                "task": k,
                "accepted": n,
                "draws": ledger[0],
                "short_native": ledger[1],
                "repeats": ledger[2],
            }
            for k, _, n, ledger in result
        ]
        np.save(out / (domain + ".npy"), np.stack([v for _, v, _, _ in result]))
        (out / (domain + ".json")).write_text(json.dumps(descr))
        print(
            domain,
            "target extra",
            budget,
            "minimum",
            min(r["accepted"] for r in descr),
            "total",
            sum(r["accepted"] for r in descr),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--extra", type=int, default=128)
    p.add_argument("--programs", type=int, default=128)
    p.add_argument("--selection-seed", type=int, default=490008)
    p.add_argument("--exclude-primary", action="store_true")
    a = p.parse_args()
    generate(a.data, a.out, a.extra, a.programs, a.selection_seed, a.exclude_primary)
