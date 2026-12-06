"""Native reference executions followed by identical input/output packing."""

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.brainfuck_nli.synthesis import simulate

from .mlmp_data import HIGHER, MLMP, in_scope

PAD = 257
EOS = 256
WIDTH = 33


def pack(values):
    if len(values) >= WIDTH or any(v < 0 or v >= 256 for v in values):
        raise ValueError("Value outside the common representation")
    result = np.full(WIDTH, PAD, dtype=np.int16)
    result[: len(values)] = list(values)
    result[len(values)] = EOS
    return result


@lru_cache
def sampler():
    sys.path.insert(0, str(MLMP))
    from src.data.sampler import RuleIOSampler

    return RuleIOSampler(num_io_pairs=4)


def ml_fingerprint(source):
    from contextlib import suppress

    sample = sampler()
    from src.data.sampler import _alarm

    fn = sample._compile(source)
    rng = random.Random(713149)
    vector = []
    for length in list(range(16)) * 8:
        x = [rng.randint(0, 100) for _ in range(length)]
        value = None
        with suppress(Exception), _alarm(0.05):
            y = fn(x)
            if isinstance(y, list) and len(y) <= 15 and all(isinstance(i, int) for i in y):
                value = [i % 100 for i in y]
        vector.append(value)
    return hashlib.sha256(json.dumps(vector, separators=(",", ":")).encode()).hexdigest()


def generate_program(args):
    domain, idx, row, episodes, seed = args
    draws = []
    failures = []
    if domain == "brainfuck":
        rng = np.random.default_rng(np.random.SeedSequence([seed, idx]))
        xs = rng.integers(256, size=(episodes * 4, 16), dtype=np.uint8)
        ys = simulate(row["term"], xs)
        for offset in range(0, len(xs), 4):
            draws.append(
                np.array(
                    [
                        [pack(x), pack(y)]
                        for x, y in zip(xs[offset : offset + 4], ys[offset : offset + 4])
                    ]
                )
            )
    else:
        for repeat in range(episodes):
            key = int(np.random.SeedSequence([seed, idx, repeat]).generate_state(1)[0])
            pairs = sampler().sample(row["source"], random.Random(key))
            if len(pairs) == 4:
                draws.append(np.array([[pack(x), pack(y)] for x, y in pairs]))
            else:
                failures.append([repeat, len(pairs)])
    return idx, draws, failures


def prepare(root, workers):
    out = root / "data"
    out.mkdir(exist_ok=False)
    native = root / "native-synthesis-v2"
    source_map = {}
    for file in ("enum_corpus.json", "rl_corpus.json"):
        for r in json.loads((native / file).read_text()):
            if r["type"] == "list[int]" and in_scope(r["program"]):
                source_map.setdefault(r["program"], file)
    rule = [
        json.loads(line)["source"]
        for line in (root / "rule/examples.jsonl").read_text().splitlines()
    ]
    srcs = sorted(source_map)
    with ProcessPoolExecutor(workers) as pool:
        rule_keys = set(pool.map(ml_fingerprint, rule, chunksize=4))
        keys = list(pool.map(ml_fingerprint, srcs, chunksize=16))
    ml = []
    for source, key in zip(srcs, keys):
        bucket = int(key[:8], 16) % 100
        split = (
            "rule_overlap"
            if key in rule_keys
            else ("test" if bucket < 12 else "dev" if bucket < 22 else "train")
        )
        ml.append(
            {
                "source": source,
                "signature": key,
                "split": split,
                "origin": source_map[source],
                "operators": sorted(set(HIGHER.findall(source))),
            }
        )
    bf = json.loads(Path("runs/brainfuck-nli-synth-20261122-v1/training/programs.json").read_text())
    for r in bf:
        r["split"] = (
            "test"
            if r["partition"] == "validation"
            else ("dev" if int(r["fingerprint"][:8], 16) % 10 == 0 else "train")
        )
    for domain, rows in [("brainfuck", bf), ("mlmp", ml)]:
        (out / (domain + "-programs.json")).write_text(json.dumps(rows))
        for split in ("train", "dev", "test"):
            specs = [
                (domain, i, r, 32 if split == "train" else 2, 724311)
                for i, r in enumerate(rows)
                if r["split"] == split
            ]
            data = []
            ids = []
            fails = {}
            with ProcessPoolExecutor(workers) as pool:
                for i, samples, failed in pool.map(generate_program, specs, chunksize=4):
                    data.extend(samples)
                    ids.extend([i] * len(samples))
                    if failed:
                        fails[i] = failed
            path = out / f"{domain}-{split}"
            np.save(str(path) + ".npy", np.array(data))
            np.save(str(path) + "-ids.npy", np.array(ids))
            Path(str(path) + "-failures.json").write_text(json.dumps(fails))
            print(
                domain,
                split,
                len(specs),
                len(data),
                "episodes; failed",
                sum(map(len, fails.values())),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    prepare(a.root, a.workers)
