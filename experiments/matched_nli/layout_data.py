"""Shared per-input-length I/O observations for learning list addressing layouts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .probes import reference


def one(job):
    domain, index, row, lengths, maxarg = job
    rng = np.random.default_rng(np.random.SeedSequence([733107, index]))
    records = []
    for n in lengths:
        xs = rng.integers(maxarg + 1, size=(32, n), dtype=np.uint8)
        outputs = reference(domain, row, xs)
        records.append((xs, outputs))
    return records


def prepare(data, out):
    import pickle

    out.mkdir(exist_ok=False)
    for domain in ("brainfuck", "mlmp"):
        bank = json.loads((data / f"{domain}-programs.json").read_text())
        arr = np.load(data / f"{domain}-train.npy", mmap_mode="r")
        ids = np.unique(np.load(data / f"{domain}-train-ids.npy"))
        lens = set()
        maxarg = 0
        for b in np.array_split(arr[:, :, 0], 128):
            lens.update(np.unique((b < 256).sum(-1)).tolist())
            maxarg = max(maxarg, int(b[b < 256].max()))
        with ProcessPoolExecutor(12) as pool, (out / (domain + ".pkl")).open("xb") as f:
            jobs = [(domain, int(i), bank[i], sorted(lens), maxarg) for i in ids]
            for i, observations in zip(ids, pool.map(one, jobs, chunksize=8)):
                pickle.dump((int(i), observations), f, protocol=5)
        print(domain, len(ids), sorted(lens), maxarg, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    prepare(a.data, a.output)
