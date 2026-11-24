"""Draw independent native support banks and audit natural input repetition."""

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import pack, sampler
from .probes import reference


def native_draw(job):
    domain, i, source, budget, seed = job
    seq = np.random.SeedSequence([seed, i])
    nr = np.random.default_rng(seq)
    pr = random.Random(int(seq.generate_state(1)[0]))
    accepted = []
    inputs = set()
    calls = short = 0
    while len(accepted) < budget and calls < 2 * budget:
        calls += 1
        if domain == "brainfuck":
            x = nr.integers(256, size=(4, 16), dtype=np.uint8)
            pairs = list(zip(x, reference(domain, source, x)))
        else:
            pairs = sampler().sample(source["source"], pr)
        short += len(pairs) < 4
        for x, y in pairs:
            inputs.add(bytes(x))
            accepted.append([pack(x), pack(y)])
            if len(accepted) == budget:
                break
    result = np.full((budget, 2, 33), 257, np.int16)
    if accepted:
        result[: len(accepted)] = accepted
    return result, {
        "task": i,
        "accepted": len(accepted),
        "distinct": len(inputs),
        "draws": calls,
        "short_native": short,
    }


def create(data, roster, out, budget, seed):
    out.mkdir(exist_ok=False)
    for d in ("brainfuck", "mlmp"):
        bank = json.loads((data / f"{d}-programs.json").read_text())
        tasks = [r["task"] for r in json.loads((roster / (d + ".json")).read_text())]
        with ProcessPoolExecutor(12) as pool:
            rows = list(
                pool.map(native_draw, [(d, i, bank[i], budget, seed) for i in tasks], chunksize=2)
            )
        arrays, manifest = zip(*rows)
        np.save(out / (d + ".npy"), np.stack(arrays))
        (out / (d + ".json")).write_text(json.dumps(manifest))
        print(
            d,
            "programs",
            len(tasks),
            "pairs",
            sum(r["accepted"] for r in manifest),
            "distinct",
            sum(r["distinct"] for r in manifest),
            flush=True,
        )


def score(data, pool, results):
    summary = {}
    for d in ("brainfuck", "mlmp"):
        ids = np.load(data / f"{d}-dev-ids.npy")
        arr = np.load(data / f"{d}-dev.npy", mmap_mode="r")
        extra = np.load(pool / (d + ".npy"), mmap_mode="r")
        manifest = json.loads((pool / (d + ".json")).read_text())
        indices = {r["task"]: j for j, r in enumerate(manifest)}
        keys = {}
        counts = {k: [0, 0] for k in ("all", "new_input", "repeated_input")}
        seen = set()
        for line in (results / (d + ".jsonl")).read_text().splitlines():
            r = json.loads(line)
            i = r["task"]
            q = r["fold"]
            if (i, q) in seen:
                raise ValueError("Duplicate scored query")
            seen.add((i, q))
            task = arr[np.flatnonzero(ids == i)[0]]
            x = task[q, 0].tobytes()
            budget = r["supports"] - 3
            if not 0 <= budget <= manifest[indices[i]]["accepted"]:
                raise ValueError("Recorded budget exceeds available context")
            if (i, budget) not in keys:
                keys[i, budget] = {row.tobytes() for row in extra[indices[i], :budget, 0]}
            repeated = x in keys[i, budget] or any(
                x == v.tobytes() for j, v in enumerate(task[:, 0]) if j != q
            )
            truth = task[q, 1]
            truth = truth[truth < 256].tolist()
            assert r["expected"] == truth
            label = "repeated_input" if repeated else "new_input"
            for key in ("all", label):
                counts[key][0] += r["predicted"] == truth
                counts[key][1] += 1
        if seen != {(i, q) for i in indices for q in range(4)}:
            raise ValueError("Incomplete scoring ledger")
        summary[d] = counts
    print(json.dumps(summary, indent=2))
    (results / "native-novelty.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="job", required=True)
    c = sub.add_parser("create")
    s = sub.add_parser("score")
    for p, names in [(c, ("data", "roster", "out")), (s, ("data", "pool", "results"))]:
        for k in names:
            p.add_argument(k, type=Path)
    c.add_argument("--budget", type=int, default=1024)
    c.add_argument("--seed", type=int, default=327011)
    a = parser.parse_args()
    if a.job == "create":
        create(a.data, a.roster, a.out, a.budget, a.seed)
    else:
        score(a.data, a.pool, a.results)
