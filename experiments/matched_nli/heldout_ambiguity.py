"""Independent native MLMP information diagnostic on entirely unseen programs."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from .data import sampler
from .mlmp_data import in_scope
from .verify_data import audit_fingerprint


@lru_cache
def sources(path):
    return json.loads(Path(path).read_text())


def one(job):
    path, seed = job
    functions = sources(path)
    gen = sampler()
    buckets = [defaultdict(Counter) for _ in range(4)]
    failures = 0
    for _, s in functions:
        pairs = gen.sample(s, random.Random(seed))
        if len(pairs) != 4:
            failures += 1
            continue
        encoded = [(bytes(x), bytes(y)) for x, y in pairs]
        for k, (x, y) in enumerate(encoded):
            buckets[k][tuple(encoded[:k] + encoded[k + 1 :]), x][y] += 1
    wrong = sum(c.total() - max(c.values()) for b in buckets for c in b.values())
    return {
        "seed": seed,
        "total": (len(functions) - failures) * 4,
        "errors": wrong,
        "failures": failures,
    }


def run(root, out):
    out.mkdir(exist_ok=False)
    bank = root / "mlmp-881027"
    original = json.loads((root / "expanded-data/mlmp-programs.json").read_text())
    prior = {r["source"] for r in original}
    rule = [
        json.loads(l)["source"] for l in (root / "rule/examples.jsonl").read_text().splitlines()
    ]
    prior.update(rule)
    cand = {
        r["program"]
        for fname in ("enum_corpus.json", "rl_corpus.json")
        for r in json.loads((bank / fname).read_text())
        if r["type"] == "list[int]" and in_scope(r["program"]) and r["program"] not in prior
    }
    ordered = sorted(cand, key=lambda s: hashlib.sha256(("881027:" + s).encode()).digest())
    with ProcessPoolExecutor(12) as pool:
        forbidden = set(pool.map(audit_fingerprint, prior, chunksize=16))
        admitted = []
        for i in range(0, len(ordered), 512):
            chunk = ordered[i : i + 512]
            for src, fp in zip(chunk, pool.map(audit_fingerprint, chunk, chunksize=8)):
                if fp in forbidden:
                    continue
                forbidden.add(fp)
                admitted.append((fp, src))
                if len(admitted) == 8192:
                    break
            if len(admitted) == 8192:
                break
    (out / "sources.json").write_text(json.dumps(admitted))
    print("fresh distinct programs", len(admitted), flush=True)
    with ProcessPoolExecutor(12) as pool, (out / "seeds.jsonl").open("x", buffering=1) as f:
        for record in pool.map(
            one, [(str(out / "sources.json"), s) for s in range(881031, 881095)]
        ):
            f.write(json.dumps(record) + "\n")
    values = [json.loads(l) for l in (out / "seeds.jsonl").read_text().splitlines()]
    total = sum(x["total"] for x in values)
    errors = sum(x["errors"] for x in values)
    import numpy as np

    by_seed = [1 - r["errors"] / r["total"] for r in values]
    summary = {
        "programs": len(admitted),
        "seeds": len(values),
        "queries": total,
        "unavoidable_errors": errors,
        "oracle_ceiling": 1 - errors / total,
        "across_seed_se": float(np.std(by_seed, ddof=1) / np.sqrt(len(by_seed))),
        "failed_native_draws": sum(x["failures"] for x in values),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.root, a.output)
