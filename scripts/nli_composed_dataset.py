"""Generate composed NLI specifications with a canonical-function holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.nli_paper_control import data
from language_regularisation.common.provenance import seed_for, write_json
from language_regularisation.data.sequence import semantics
from language_regularisation.experiments.io import new_run

CORPUS = "nli-composed-seq-v1"
COUNTS = {"train_fit": 1_800_000, "train_outer_query": 200_000, "val_id": 5000,
          "test_id": 10_000, "test_ood": 10_000}
DEPTHS = (2, 3, 4)


def make_split(functions, seed):
    depths = np.array([meta[0] for _, meta in functions])
    familiar, held, split_info = {}, {}, {}
    for depth in DEPTHS:
        all_ids = np.flatnonzero(depths == depth)
        split_seed = seed_for(CORPUS, seed, "canonical-holdout", depth)
        shuffled = np.random.default_rng(split_seed).permutation(all_ids)
        cut = (len(shuffled) + 5) // 10
        held[depth], familiar[depth] = np.sort(shuffled[:cut]), np.sort(shuffled[cut:])
        split_info[depth] = {"seed": split_seed, "total": len(shuffled),
                             "familiar_ids": familiar[depth].tolist(),
                             "held_out_ids": held[depth].tolist()}
    return familiar, held, split_info


def distinct_inputs(rng, n, pairs):
    x = rng.integers(100, size=(n, pairs, semantics.LENGTH), dtype=np.uint8)
    for i in range(1, pairs):
        while True:
            duplicate = np.any(np.all(x[:, :i] == x[:, i:i+1], axis=2), axis=1)
            if not duplicate.any():
                break
            x[duplicate, i] = rng.integers(100, size=(duplicate.sum(), semantics.LENGTH), dtype=np.uint8)
    return x


def write_partition(root, partition, n, seed, pool, permutations, increments, chunk):
    pairs = 4 if partition.startswith("train_") else 6
    shape = (n, pairs, semantics.LENGTH)
    xs, ys = [np.lib.format.open_memmap(root / f"{partition}.{role}.npy", "w+", "u1", shape)
              for role in ("x", "y")]
    labels = np.lib.format.open_memmap(root / f"{partition}.evaluator.npy", "w+", "<u4", (n,))
    seeds = {key: seed_for(CORPUS, seed, partition, key) for key in ("depth", "function", "input")}
    rng = {key: np.random.default_rng(val) for key, val in seeds.items()}
    depths = np.resize(np.array(DEPTHS, dtype=np.uint8), n)
    rng["depth"].shuffle(depths)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        local = depths[start:stop]
        chosen = np.empty(len(local), dtype=np.uint32)
        for depth in DEPTHS:
            mask = local == depth
            chosen[mask] = rng["function"].choice(pool[depth], int(mask.sum()))
        x = distinct_inputs(rng["input"], len(local), pairs)
        y = np.take_along_axis(x, permutations[chosen, None, :], axis=2)
        xs[start:stop], ys[start:stop], labels[start:stop] = x, (y + increments[chosen, None, None]) % 100, chosen
    for arr in (xs, ys, labels):
        arr.flush()
    return seeds


def witness_tables(functions):
    # Independent evaluator: execute each BFS witness left-to-right on two probes.
    # Seq primitives permute positions and add a global constant modulo 100.
    permutations, increments = [], []
    ops = semantics.library()
    for fn, (depth, witness) in functions:
        distinct, zeros = tuple(range(semantics.LENGTH)), (0,) * semantics.LENGTH
        for name in witness:
            distinct, zeros = ops[name](distinct), ops[name](zeros)
        inc = zeros[0]
        indices = tuple((v - inc) % 100 for v in distinct)
        if len(witness) != depth or len(set(zeros)) != 1 or (indices, inc) != (fn.permutation, fn.increment):
            raise ValueError(f"Invalid canonical witness {witness}")
        permutations.append(indices)
        increments.append(inc)
    return np.array(permutations), np.array(increments, dtype=np.int16)


def verify_partition(root, partition, n, pool, functions, tables, chunk):
    labels = np.load(root / f"{partition}.evaluator.npy", mmap_mode="r")
    x, y = [np.load(root / f"{partition}.{role}.npy", mmap_mode="r") for role in ("x", "y")]
    pairs = 4 if partition.startswith("train_") else 6
    if labels.shape != (n,) or x.shape != (n, pairs, semantics.LENGTH) or y.shape != x.shape:
        raise ValueError(f"Invalid array dimensions in {partition}")
    hist = np.bincount(labels.astype(np.int64), minlength=len(functions))
    used = np.flatnonzero(hist)
    expected_ids = np.concatenate(list(pool.values()))
    if not np.isin(used, expected_ids).all() or labels.dtype != np.uint32 or x.dtype != np.uint8 or y.dtype != np.uint8:
        raise ValueError(f"Unexpected canonical family or dtype in {partition}")
    depth_counts = {d: int(hist[pool[d]].sum()) for d in DEPTHS}
    if list(depth_counts.values()) != [n // 3 + (i < n % 3) for i in range(3)]:
        raise ValueError(f"Depth quota violation in {partition}")
    perm, inc = tables
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        ix = labels[start:end]
        chunk_x = x[start:end]
        gather = chunk_x[np.arange(len(ix))[:, None, None], np.arange(pairs)[None, :, None], perm[ix, None, :]]
        if chunk_x.max() >= 100 or not np.array_equal((gather + inc[ix, None, None]) % 100, y[start:end]):
            raise ValueError(f"Source-witness replay failed in {partition} at chunk {start}")
    return {"specifications": n, "replayed_pairs": n * pairs, "depth_counts": depth_counts,
            "distinct_functions": len(used),
            "witness_primitives_observed": sorted({op for idx in used for op in functions[idx][1][1]})}


def generate(output, seed=20261205, chunk=8192, counts=None):
    counts = COUNTS if counts is None else counts
    if chunk < 1 or set(counts) != set(data.ORDER) or any(n < 3 for n in counts.values()):
        raise ValueError("Positive chunk size and at least three specifications per split required")
    root = new_run(output)
    functions = data.catalogue()
    familiar, held, split_info = make_split(functions, seed)
    manifest = {
        "version": data.VERSION, "corpus_id": CORPUS, "diagnostic": True, "status": "generating",
        "seed": seed, "counts": counts, "chunk_size": chunk, "generation_order": [],
        "length": semantics.LENGTH, "modulus": semantics.MODULUS, "training_pairs_per_specification": 4,
        "evaluation_supports": 3, "evaluation_queries": 3,
        "model_inputs": "Only ordered x/y pairs; primitive names, canonical family, depth and witnesses are evaluator-only.",
        "observation_encoding": "On disk uint8 0..99; the NLI learner encodes integer value + 1, 0 padding.",
        "sampling": "Balanced quotas at exact minimum depths 2, 3, 4 (remainder to lower depths), shuffled across specifications. Within each depth sample canonical functions uniformly with replacement. Uniform independent inputs in 0..99, repeated inputs within each specification resampled.",
        "holdout": "One seeded random 10% of canonical function IDs per depth, rounded to nearest integer (half up), reserved exclusively for test_ood. Other four partitions sample from the complement with independent depth, function and input RNG streams.",
        "deduplication": "Breadth-first exact normal forms collapse equivalent source programs before splitting. Repeated functions across specifications are intentional. Exact function/input keys audited across every pair before publishing.",
        "primitive_names": list(semantics.library()), "rng": "numpy.random.default_rng (PCG64)",
        "generator_sources_sha256": {Path(p).name: data.checksum(p) for p in (__file__, data.__file__, semantics.__file__)},
        "sampler_seeds": {}, "checksums": {}}
    write_json(root / "manifest.json", manifest)
    try:
        write_json(root / "functions.evaluator.json", [
            {"id": i, "canonical_source": fn.identifier, "minimum_depth": depth, "witness": witness}
            for i, (fn, (depth, witness)) in enumerate(functions)])
        write_json(root / "composition_split.evaluator.json", split_info)
        perm = np.array([fn.permutation for fn, _ in functions])
        inc = np.array([fn.increment for fn, _ in functions], dtype=np.uint16)
        tables = witness_tables(functions)
        summaries = {}
        for partition in data.ORDER:
            pool = held if partition == "test_ood" else familiar
            n = counts[partition]
            manifest["sampler_seeds"][partition] = write_partition(root, partition, n, seed, pool, perm, inc, chunk)
            summaries[partition] = verify_partition(root, partition, n, pool, functions, tables, chunk)
            manifest["generation_order"].append(partition)
            write_json(root / "manifest.json", manifest)
            print(json.dumps({"partition": partition, **summaries[partition]}), flush=True)
        audit = data.verify_disjoint(root, counts)
        if audit["unique_labelled_pairs"] != audit["labelled_pairs"]:
            raise ValueError("Repeated canonical function/input key within a partition")
        manifest["audit"] = {**audit, "partitions": summaries, "family_counts": {
            d: {"familiar": len(familiar[d]), "held_out": len(held[d])} for d in DEPTHS}}
        files = sorted(p for p in root.iterdir() if p.name != "manifest.json")
        manifest["checksums"] = {p.name: data.checksum(p) for p in files}
        manifest["status"] = "complete"
        write_json(root / "manifest.json", manifest)
        data.verify(root)
    except BaseException as exc:
        manifest.update(status="failed", failure=repr(exc))
        write_json(root / "manifest.json", manifest)
        raise
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default=20261205, type=int)
    parser.add_argument("--chunk-size", default=8192, type=int)
    args = parser.parse_args()
    m = generate(args.output, args.seed, args.chunk_size)
    print(json.dumps(m["audit"]), flush=True)
