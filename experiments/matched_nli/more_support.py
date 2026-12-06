"""Build an additional matched 12-pair episode arm using each native sampler."""

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.brainfuck_nli.synthesis import simulate

from .data import pack
from .mlmp_data import MLMP


@lru_cache
def ml_sampler():
    sys.path.insert(0, str(MLMP))
    from src.data.sampler import RuleIOSampler

    return RuleIOSampler(num_io_pairs=12)


def generate(job):
    domain, idx, r, draws = job
    obs = []
    fail = []
    for j in range(draws):
        seed = int(np.random.SeedSequence([874225, idx, j]).generate_state(1)[0])
        if domain == "brainfuck":
            x = np.random.default_rng(seed).integers(256, size=(12, 16), dtype=np.uint8)
            pairs = list(zip(x, simulate(r["term"], x)))
        else:
            pairs = ml_sampler().sample(r["source"], random.Random(seed))
        if len(pairs) != 12:
            fail.append((j, len(pairs)))
        else:
            obs.append(np.array([[pack(x), pack(y)] for x, y in pairs]))
    return idx, obs, fail


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    for domain in ("brainfuck", "mlmp"):
        rows = json.loads((a.data / f"{domain}-programs.json").read_text())
        for split in ("train", "dev", "test"):
            specs = [
                (domain, i, r, 12 if split == "train" else 2)
                for i, r in enumerate(rows)
                if r["split"] == split
            ]
            arr = []
            ids = []
            fail = {}
            with ProcessPoolExecutor(12) as pool:
                for i, obs, bad in pool.map(generate, specs, chunksize=4):
                    arr.extend(obs)
                    ids.extend([i] * len(obs))
                    if bad:
                        fail[i] = bad
            key = f"{domain}-{split}"
            np.save(a.output / (key + ".npy"), np.array(arr))
            np.save(a.output / (key + "-ids.npy"), np.array(ids))
            (a.output / (key + "-failures.json")).write_text(json.dumps(fail))
            print(key, len(arr), sum(map(len, fail.values())), flush=True)
