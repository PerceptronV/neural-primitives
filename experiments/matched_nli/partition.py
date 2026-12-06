"""Frozen, program-sharded evaluation on every quartet of a named partition."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .evaluate import Learner
from .mlmp_data import MLMP
from .native_context import native_draw
from .support_pool import extend


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bindings(root, part, budget, seed, protocol):
    files = [
        root / "expanded-rotation/model.pt",
        root / "expanded-layouts/layouts.npz",
        root / "expanded-predicates/predicates.pt",
    ]
    files.extend(sorted(Path(__file__).parent.glob("*.py")))
    files.extend(sorted((MLMP / "src/lang").rglob("*.py")))
    files.extend([MLMP / "src/data/sampler.py", Path("experiments/brainfuck_nli/synthesis.py")])
    for d in ("brainfuck", "mlmp"):
        files.extend(
            root / "data" / f"{d}-{name}"
            for name in ("programs.json", part + ".npy", part + "-ids.npy")
        )
    return {
        "partition": part,
        "budget": budget,
        "seed": seed,
        "protocol": protocol,
        "files": {str(p): sha(p) for p in files},
    }


def scored(model, task, bank, cache):
    keys = {x.tobytes() for x in bank[:, 0]}
    for q, (x, y) in enumerate(task):
        other = np.delete(task, q, axis=0)
        support = np.concatenate((other, bank))
        query = x[x < 256].astype(int)
        pred, route = model.predict(support, query, cache)
        truth = y[y < 256].tolist()
        known = x.tobytes() in keys or any(np.array_equal(x, z) for z in other[:, 0])
        yield {
            "fold": q,
            "supports": len(support),
            "seen_input": known,
            "route": route,
            "expected": truth,
            "predicted": pred,
        }


@torch.inference_mode()
def worker(a):
    if a.shards < 1 or not 0 <= a.shard < a.shards or a.supports < 3:
        raise ValueError("Invalid evaluation parameters")
    a.out.mkdir(exist_ok=False)
    config = bindings(a.root, a.part, a.supports, a.seed, a.context)
    (a.out / "binding.json").write_text(
        json.dumps(config | {"shard": a.shard, "shards": a.shards}, indent=2)
    )
    torch.set_num_threads(1)
    model = Learner(a.root, a.device)
    for d in ("brainfuck", "mlmp"):
        folder = a.root / "data"
        programs = json.loads((folder / f"{d}-programs.json").read_text())
        ids = np.load(folder / f"{d}-{a.part}-ids.npy")
        arr = np.load(folder / f"{d}-{a.part}.npy", mmap_mode="r")
        todo = np.unique(ids)[a.shard :: a.shards]
        total = correct = 0
        with (a.out / (d + ".jsonl")).open("x", buffering=1) as f:
            for i in map(int, todo):
                if programs[i]["split"] != a.part:
                    raise ValueError("Program partition disagreement")
                budget = a.supports - 3
                if a.context == "native":
                    # Construct the bank before opening any query episode.
                    raw, ledger = native_draw((d, i, programs[i], budget, a.seed))
                    bank = raw[: ledger["accepted"]]
                    cache = []
                for episode, j in enumerate(np.flatnonzero(ids == i)):
                    task = arr[j]
                    if a.context == "excluded":
                        _, raw, n, stats = extend((d, i, programs[i], episode, task, budget))
                        bank = raw[:n]
                        cache = []
                        ledger = {
                            "accepted": n,
                            "draws": stats[0],
                            "short_native": stats[1],
                            "repeats": stats[2],
                        }
                    h = hashlib.sha256(bank.tobytes()).hexdigest()
                    if len(bank) and (episode == 0 or a.context == "excluded"):
                        directory = a.out / "contexts" / d
                        directory.mkdir(exist_ok=True, parents=True)
                        bank_episode = 0 if a.context == "native" else episode
                        np.savez_compressed(directory / f"{i}-{bank_episode}.npz", support=bank)
                    for r in scored(model, task, bank, cache):
                        f.write(
                            json.dumps(
                                r | {"task": i, "episode": episode, "bank_hash": h, "draw": ledger}
                            )
                            + "\n"
                        )
                        total += 1
                        correct += r["predicted"] == r["expected"]
        print(d, len(todo), correct, total, flush=True)
    (a.out / "done.json").write_text(json.dumps({"shard": a.shard}))


def merge(root, run):
    shards = sorted(path for path in run.glob("shard-*") if path.is_dir())
    if not shards:
        raise ValueError("Missing shards")
    bind = [json.loads((p / "binding.json").read_text()) for p in shards]
    N = bind[0]["shards"]
    key = {k: v for k, v in bind[0].items() if k != "shard"}
    if (
        len(shards) != N
        or {v["shard"] for v in bind} != set(range(N))
        or any({k: x for k, x in v.items() if k != "shard"} != key for v in bind)
    ):
        raise ValueError("Incompatible or incomplete shard bindings")
    summary = {}
    for d in ("brainfuck", "mlmp"):
        part = key["partition"]
        ids = np.load(root / "data" / f"{d}-{part}-ids.npy")
        arr = np.load(root / "data" / f"{d}-{part}.npy", mmap_mode="r")
        mapping = {int(k): np.flatnonzero(ids == k) for k in np.unique(ids)}
        expected = {
            (k, e, q)
            for k, indices in mapping.items()
            for e in range(len(indices))
            for q in range(4)
        }
        counts = defaultdict(Counter)
        seen = set()
        tasks = defaultdict(lambda: [0, 0])
        for p, v in zip(shards, bind):
            if json.loads((p / "done.json").read_text())["shard"] != v["shard"]:
                raise ValueError("Incomplete worker")
            allowed = np.unique(ids)[v["shard"] :: N]
            for line in (p / (d + ".jsonl")).read_text().splitlines():
                r = json.loads(line)
                i, e, q = r["task"], r["episode"], r["fold"]
                if (i, e, q) in seen or (i, e, q) not in expected or i not in allowed:
                    raise ValueError("Duplicate or foreign query")
                seen.add((i, e, q))
                truth = arr[mapping[i][e], q, 1]
                truth = truth[truth < 256].tolist()
                if truth != r["expected"]:
                    raise ValueError("Reference label disagreement")
                correct = truth == r["predicted"]
                for tag in ("all", "repeated_input" if r["seen_input"] else "new_input"):
                    counts[tag]["total"] += 1
                    counts[tag]["exact"] += correct
                tasks[i][0] += correct
                tasks[i][1] += 1
        if seen != expected:
            raise ValueError("Missing queries")
        vals = np.array(list(tasks.values()))
        rng = np.random.default_rng(701039)
        samples = vals[rng.integers(len(vals), size=(2000, len(vals)))].sum(1)
        summary[d] = {
            "programs": len(tasks),
            "counts": dict(counts),
            "program_bootstrap_95": np.quantile(
                samples[:, 0] / samples[:, 1], [0.025, 0.975]
            ).tolist(),
        }
    with (run / "summary.json").open("x") as f:
        json.dump({"binding": key, "domains": summary}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="job", required=True)
    w = sub.add_parser("worker")
    m = sub.add_parser("merge")
    for s in (w, m):
        s.add_argument("root", type=Path)
        s.add_argument("out", type=Path)
    w.add_argument("--context", choices=["native", "excluded"], required=True)
    w.add_argument("--part", choices=["dev", "test"], required=True)
    w.add_argument("--supports", type=int, required=True)
    w.add_argument("--seed", type=int, default=327011)
    w.add_argument("--shards", type=int, required=True)
    w.add_argument("--shard", type=int, required=True)
    w.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if a.job == "worker":
        worker(a)
    else:
        merge(a.root, a.out)
