"""Paired training-I/O probes shared by the two domains.

Record the same observations on both tasks; only the reference evaluator and
native input alphabet differ. Query-time inference has no access to this module.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.brainfuck_nli.synthesis import simulate

from .data import sampler

LAND = np.array([0, 1, 7, 13, 31, 64, 89])
RINGS = (100, 256)


def reference(domain, row, x):
    if domain == "brainfuck":
        return simulate(row["term"], x)
    native = sampler()
    from src.data.sampler import _alarm

    fn = native._compile(row["source"])
    out = []
    for arg in x:
        try:
            with _alarm(0.05):
                y = fn(arg.tolist())
            out.append(
                bytes(v % 100 for v in y)
                if isinstance(y, list) and len(y) <= 15 and all(isinstance(v, int) for v in y)
                else None
            )
        except Exception:  # noqa: BLE001 - mirror the native sampler
            out.append(None)
    return out


def probe(job):
    domain, idx, row, anchors, maxarg = job
    rng = np.random.default_rng(np.random.SeedSequence([305594, idx]))
    tokens = []
    examples = []
    for x in anchors:
        n = len(x)
        if n == 0:
            continue
        # The length is itself an ordinary predicted field. Probe each argument
        # at landmarks plus additional random values under the same schedule.
        cols = np.concatenate(
            (np.broadcast_to(LAND, (n, len(LAND))), rng.integers(maxarg + 1, size=(n, 24))), axis=1
        )
        changed = np.broadcast_to(x, (n, cols.shape[1], n)).copy()
        for j in range(n):
            changed[j, :, j] = cols[j]
        ys = reference(domain, row, changed.reshape(-1, n))
        base = reference(domain, row, x[None])[0]
        if base is None:
            continue
        fields = len(base) + 1
        vals = np.full((len(ys), fields), -1, np.int16)
        for j, y in enumerate(ys):
            if y is not None:
                vals[j, 0] = len(y)
                if len(y) == len(base):
                    vals[j, 1:] = list(y)
        vals = vals.reshape(n, cols.shape[1], fields)
        valid = (vals >= 0) & (vals[:, :1] >= 0)
        for ring in RINGS:
            # Both circle representations are proposed for every program.
            if max([len(base), *base]) >= ring:
                continue
            good = valid & (vals < ring) & (vals[:, :1] < ring)
            dif = (vals - vals[:, :1]) % ring
            signatures = np.full((fields, n), -1, np.int32)
            local = {}
            for f in range(fields):
                for j in range(n):
                    if not good[j, : len(LAND), f].all():
                        continue
                    key = bytes(dif[j, 1 : len(LAND), f].astype(np.uint8))
                    if key not in local:
                        local[key] = len(local)
                    signatures[f, j] = local[key]
                    take = good[j, :, f]
                    tokens.append(
                        (
                            ring,
                            key,
                            cols[j, take].astype(np.uint8).tobytes(),
                            dif[j, take, f].astype(np.uint8).tobytes(),
                        )
                    )
            examples.append((ring, x, bytes([len(base)]) + base, list(local), signatures))
    return tokens, examples


def aggregate(data, out):
    out.mkdir(exist_ok=False)
    jobs = []
    for domain in ("brainfuck", "mlmp"):
        r = json.loads((data / f"{domain}-programs.json").read_text())
        a = np.load(data / f"{domain}-train.npy", mmap_mode="r")
        ids = np.load(data / f"{domain}-train-ids.npy")
        # Learn the native argument range from the observed training inputs.
        maxarg = max(int(s[s < 256].max()) for s in np.array_split(a[:, :, 0], 128))
        for i, first, n in zip(*np.unique(ids, return_index=True, return_counts=True)):
            rng = np.random.default_rng(np.random.SeedSequence([90133, int(i)]))
            xs = a[first + rng.integers(n, size=5), rng.integers(4, size=5), 0]
            anchors = [x[x < 256].astype(np.uint8) for x in xs]
            jobs.append((domain, int(i), r[i], anchors, maxarg))
    # Two-pass discovery avoids storing a byte-by-byte histogram for rare
    # accidental signatures. Temporary shards contain I/O effects only.
    import pickle
    from collections import defaultdict

    counts = Counter()
    tmp = out / "observations.pkl"
    with ProcessPoolExecutor(12) as pool, tmp.open("xb") as f:
        for tok, ex in pool.map(probe, jobs, chunksize=4):
            counts.update((ring, k) for ring, k, _, _ in tok)
            pickle.dump((tok, ex), f, protocol=5)
    keys = [k for k, n in counts.most_common() if n >= 10]
    print("candidate instruction signatures", len(keys), flush=True)
    # Sparse histograms store only arg/response combinations actually seen.
    # Restrict table count by a fixed statistical support threshold.
    index = {key: i for i, key in enumerate(keys)}
    hist = [defaultdict(int) for _ in keys]
    examples = []
    with tmp.open("rb") as f:
        for _ in jobs:
            tok, ex = pickle.load(f)
            for ring, key, args, vals in tok:
                i = index.get((ring, key))
                if i is not None:
                    for a, b in zip(args, vals):
                        hist[i][a * 256 + b] += 1
            for ring, x, y, lookup, seq in ex:
                inds = np.array([index.get((ring, k), -1) for k in lookup] + [-1])
                examples.append((ring, x, y, inds[seq].astype(np.int32)))
    tables = np.zeros((len(keys), 256), np.uint8)
    coverage = np.zeros_like(tables, dtype=bool)
    for i, v in enumerate(hist):
        best = np.zeros(256, np.int64)
        for k, n in v.items():
            a, b = divmod(k, 256)
            if n > best[a]:
                best[a] = n
                tables[i, a] = b
                coverage[i, a] = True
    np.savez_compressed(
        out / "effects.npz",
        rings=np.array([r for r, k in keys]),
        tables=tables,
        coverage=coverage,
        counts=np.array([counts[k] for k in keys]),
    )
    with (out / "sequences.pkl").open("xb") as f:
        pickle.dump(examples, f, protocol=5)
    print(
        "recorded", len(examples), "paired contexts for", len(jobs), "training programs", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    aggregate(a.data, a.output)
