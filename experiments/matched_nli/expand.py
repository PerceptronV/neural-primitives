"""Extend training only. Preserve held-out files and reject source/signature overlap."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.brainfuck_nli.synthesis import probes, simulate

from .data import generate_program, ml_fingerprint
from .mlmp_data import HIGHER, in_scope

SEEDS = (837041, 837042)
BF_PROBES = np.vstack(
    (probes(700119), np.random.default_rng(700121).integers(256, size=(96, 16), dtype=np.uint8))
)


def bf_signature(row):
    vals = simulate(row["term"], BF_PROBES)
    return hashlib.sha256(b"".join(bytes([len(y)]) + y for y in vals)).hexdigest()


def prepare(root, out, budget):
    original = root / "data"
    out.mkdir(exist_ok=False)
    for domain in ("brainfuck", "mlmp"):
        rows = json.loads((original / f"{domain}-programs.json").read_text())
        before = len(rows)
        src = {r["source"] for r in rows}
        if domain == "brainfuck":
            with ProcessPoolExecutor(12) as pool:
                keys = set(pool.map(bf_signature, rows, chunksize=32))
        else:
            keys = {r["signature"] for r in rows}
            rr = [
                json.loads(s)["source"]
                for s in (root / "rule/examples.jsonl").read_text().splitlines()
            ]
            keys.update(map(ml_fingerprint, rr))
        summaries = []
        for seed in SEEDS:
            bank = root / f"{domain}-{seed}"
            if domain == "brainfuck":
                candidates = [
                    r
                    for r in json.loads((bank / "programs.json").read_text())
                    if r["partition"] == "train"
                ]
            else:
                candidates = [
                    {
                        "source": r["program"],
                        "origin": str(p.name),
                        "operators": sorted(set(HIGHER.findall(r["program"]))),
                    }
                    for p in (bank / "enum_corpus.json", bank / "rl_corpus.json")
                    for r in json.loads(p.read_text())
                    if r["type"] == "list[int]" and in_scope(r["program"])
                ]
            candidates.sort(
                key=lambda r: hashlib.sha256((str(seed) + r["source"]).encode()).digest()
            )
            candidates = [r for r in candidates if r["source"] not in src]
            num = 0
            with ProcessPoolExecutor(12) as pool:
                for i in range(0, len(candidates), 512):
                    chunk = candidates[i : i + 512]
                    fps = (
                        pool.map(bf_signature, chunk, chunksize=16)
                        if domain == "brainfuck"
                        else pool.map(ml_fingerprint, [r["source"] for r in chunk], chunksize=12)
                    )
                    for r, key in zip(chunk, fps):
                        if key in keys or r["source"] in src:
                            continue
                        keys.add(key)
                        src.add(r["source"])
                        r["split"] = "train"
                        r["signature"] = key
                        rows.append(r)
                        num += 1
                        if num == budget:
                            break
                    if num == budget:
                        break
            if num != budget:
                raise ValueError(f"Insufficient admitted programs: {domain} {seed} {num}")
            summaries.append((seed, num))
        (out / f"{domain}-programs.json").write_text(json.dumps(rows))
        jobs = [(domain, i, rows[i], 32, 724311) for i in range(before, len(rows))]
        extra = []
        ids = []
        fail = {}
        with ProcessPoolExecutor(12) as pool:
            for i, data, bad in pool.map(generate_program, jobs, chunksize=4):
                extra.extend(data)
                ids.extend([i] * len(data))
                if bad:
                    fail[i] = bad
        base = np.load(original / f"{domain}-train.npy", mmap_mode="r")
        full = np.lib.format.open_memmap(
            out / f"{domain}-train.npy",
            mode="w+",
            dtype=base.dtype,
            shape=(len(base) + len(extra), *base.shape[1:]),
        )
        full[: len(base)] = base
        full[len(base) :] = extra
        full.flush()
        np.save(
            out / f"{domain}-train-ids.npy",
            np.r_[np.load(original / f"{domain}-train-ids.npy"), ids],
        )
        previous = json.loads((original / f"{domain}-train-failures.json").read_text())
        (out / f"{domain}-train-failures.json").write_text(json.dumps({**previous, **fail}))
        for split in ("dev", "test"):
            for p in original.glob(f"{domain}-{split}*"):
                (out / p.name).symlink_to(p.resolve())
        print(
            domain,
            summaries,
            "extra quartets",
            len(extra),
            "failed",
            sum(map(len, fail.values())),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--budget", type=int, default=2048)
    a = p.parse_args()
    prepare(a.root, a.output, a.budget)
