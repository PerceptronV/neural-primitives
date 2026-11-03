"""Compact, final-first Seq-v2 specifications at the paper's training scale.

Functions retain exact Seq-v1 semantics. The new NumPy RNG namespace and binary
format are explicit; no historical corpus or source distribution is overwritten.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from language_regularisation.common.provenance import seed_for, write_json
from language_regularisation.data.sequence.semantics import enumerate_normal_forms
from language_regularisation.experiments.io import new_run, verify_file

ORDER = ("test_ood", "test_id", "val_id", "train_outer_query", "train_fit")
VERSION = "nli-seq-compact-v2"


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def catalogue():
    return sorted(enumerate_normal_forms().items(), key=lambda item: item[0].identifier)


def verify_disjoint(root, counts):
    """Exact source/input keys, including every support and query, across partitions."""
    total = sum(n * (4 if p.startswith("train_") else 6) for p, n in counts.items())
    keys = np.empty(total, dtype=[("function", "<u4"), ("input", "V20"), ("partition", "u1")])
    offset = 0
    for part_id, partition in enumerate(ORDER):
        x = np.load(root / f"{partition}.x.npy", mmap_mode="r")
        labels = np.load(root / f"{partition}.evaluator.npy", mmap_mode="r")
        n = x.shape[0] * x.shape[1]
        keys["function"][offset:offset + n] = np.repeat(labels, x.shape[1])
        keys["input"][offset:offset + n] = np.ascontiguousarray(x).reshape(-1, 20).view("V20").ravel()
        keys["partition"][offset:offset + n] = part_id
        offset += n
    keys.sort(order=["function", "input", "partition"])
    same = (keys["function"][1:] == keys["function"][:-1]) & (keys["input"][1:] == keys["input"][:-1])
    overlap = same & (keys["partition"][1:] != keys["partition"][:-1])
    if overlap.any():
        raise ValueError(f"Cross-partition canonical task/input collision: {int(overlap.sum())}")
    return {"labelled_pairs": total, "unique_labelled_pairs": total - int(same.sum()),
            "cross_partition_collisions": 0, "method": "Exact sorted function-ID + 20-byte input keys"}


def generate(root, counts, seed, chunk_size=8192):
    root = new_run(root)
    if set(counts) != set(ORDER) or any(type(n) is not int or n < 1 for n in counts.values()):
        raise ValueError("All five partitions require positive integer episode counts")
    functions = catalogue()
    permutations = np.array([fn.permutation for fn, _ in functions], dtype=np.int64)
    increments = np.array([fn.increment for fn, _ in functions], dtype=np.uint16)
    depths = np.array([meta[0] for _, meta in functions])
    pools = {depth: np.flatnonzero(depths == depth) for depth in range(1, 5)}
    write_json(root / "functions.evaluator.json", [
        {"id": i, "canonical_source": fn.identifier, "minimum_depth": depth, "witness": witness}
        for i, (fn, (depth, witness)) in enumerate(functions)])
    manifest = {"version": VERSION, "status": "generating", "diagnostic": True,
                "counts": counts, "seed": seed, "chunk_size": chunk_size,
                "generation_order": [], "checksums": {}, "length": 20, "modulus": 100,
                "training_pairs_per_specification": 4, "evaluation_supports": 3,
                "evaluation_queries": 3, "observation_encoding": "integer value + 1; 0 is unused padding; fixed length20",
                "model_inputs": "Only x/y arrays; evaluator files never enter model arguments"}
    try:
        for partition in ORDER:
            n, pairs = counts[partition], 4 if partition.startswith("train_") else 6
            rng = np.random.default_rng(seed_for(VERSION, seed, partition))
            xs = np.lib.format.open_memmap(root / f"{partition}.x.npy", mode="w+", dtype="u1", shape=(n, pairs, 20))
            ys = np.lib.format.open_memmap(root / f"{partition}.y.npy", mode="w+", dtype="u1", shape=(n, pairs, 20))
            ids = np.lib.format.open_memmap(root / f"{partition}.evaluator.npy", mode="w+", dtype="<u4", shape=(n,))
            for start in range(0, n, chunk_size):
                stop = min(start + chunk_size, n)
                size = stop - start
                if partition == "test_ood":
                    desired_depth = 2 + np.arange(start, stop) % 3
                    selected = np.empty(size, dtype=np.uint32)
                    for depth in (2, 3, 4):
                        mask = desired_depth == depth
                        selected[mask] = rng.choice(pools[depth], size=int(mask.sum()))
                else:
                    selected = rng.choice(pools[1], size=size)
                # All ordered inputs sampled before any outputs; iid order is output-independent.
                x = rng.integers(0, 100, size=(size, pairs, 20), dtype=np.uint8)
                for i in range(pairs):
                    for j in range(i):
                        if np.any(np.all(x[:, i] == x[:, j], axis=1)):
                            raise ValueError("Repeated input inside an episode; retain censored generation")
                y = (np.take_along_axis(x, permutations[selected, None, :], axis=2).astype(np.uint16)
                     + increments[selected, None, None]) % 100
                xs[start:stop], ys[start:stop], ids[start:stop] = x, y.astype(np.uint8), selected
            xs.flush()
            ys.flush()
            ids.flush()
            for suffix in ("x", "y", "evaluator"):
                name = f"{partition}.{suffix}.npy"
                manifest["checksums"][name] = checksum(root / name)
            manifest["generation_order"].append(partition)
            write_json(root / "manifest.json", manifest)
            print(json.dumps({"generated": partition, "episodes": n}), flush=True)
        manifest["audit"] = verify_disjoint(root, counts)
        manifest["checksums"]["functions.evaluator.json"] = checksum(root / "functions.evaluator.json")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest["status"], manifest["failure"] = "failed", repr(error)
        raise
    finally:
        write_json(root / "manifest.json", manifest)
    return manifest


def verify(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["version"] != VERSION:
        raise ValueError("Incomplete or foreign corpus")
    for name, digest in manifest["checksums"].items():
        verify_file(root / name, digest)
    return manifest


def learner_arrays(root, partition, device="cpu"):
    """Load only observable pairs. Function IDs, witnesses and depths are absent."""
    root = Path(root)
    return {key: torch.from_numpy(np.load(root / f"{partition}.{key}.npy")).to(device)
            for key in ("x", "y")}
