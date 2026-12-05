"""Add the fourth support or fifth training pair to each sealed composition episode."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.nli_paper_control import data
from language_regularisation.common.provenance import seed_for, write_json
from language_regularisation.data.sequence import semantics
from language_regularisation.experiments.io import new_run
from scripts import nli_composed_dataset as composed

VERSION = "nli-composed-lab-pairs-v1"
LENGTH = semantics.LENGTH


def write_and_verify(base, root, partition, count, seed, functions, witness, chunk):
    ids = np.load(base / f"{partition}.evaluator.npy", mmap_mode="r")
    if ids.shape != (count,):
        raise ValueError(f"Invalid base labels in {partition}")
    perm = np.array([fn.permutation for fn, _ in functions])
    inc = np.array([fn.increment for fn, _ in functions], dtype=np.int16)
    rng = np.random.default_rng(seed)
    xs, ys = [np.lib.format.open_memmap(root / f"{partition}.{k}.npy", mode="w+",
                                        dtype=np.uint8, shape=(count, LENGTH)) for k in ("x", "y")]
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        labels = ids[start:stop]
        x = rng.integers(0, semantics.MODULUS, size=(stop - start, LENGTH), dtype=np.uint8)
        xs[start:stop] = x
        ys[start:stop] = (np.take_along_axis(x, perm[labels], axis=1) + inc[labels, None]) % semantics.MODULUS
    xs.flush()
    ys.flush()
    del xs, ys
    xs, ys = [np.load(root / f"{partition}.{k}.npy", mmap_mode="r") for k in ("x", "y")]
    wperm, winc = witness
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        labels = ids[start:stop]
        x = xs[start:stop]
        expected = (x[np.arange(len(x))[:, None], wperm[labels]] + winc[labels, None]) % semantics.MODULUS
        if x.max() >= semantics.MODULUS or not np.array_equal(expected, ys[start:stop]):
            raise ValueError(f"Independent primitive witness replay failed in {partition} at {start}")


def audit_collisions(base, root, counts):
    """Sort the exact canonical function ID and all 20 input bytes as a single key."""
    total = sum(n * (5 if part.startswith("train_") else 7) for part, n in counts.items())
    keys = np.empty(total, dtype=[("function", "<u4"), ("input", "V20")])
    offset = 0
    for part, n in counts.items():
        ids = np.load(base / f"{part}.evaluator.npy", mmap_mode="r")
        for folder in (base, root):
            x = np.load(folder / f"{part}.x.npy", mmap_mode="r").reshape(n, -1, LENGTH)
            episodes, pairs = x.shape[:2]
            end = offset + episodes * pairs
            keys["function"][offset:end] = np.repeat(ids, pairs)
            keys["input"][offset:end] = x.reshape(-1, LENGTH).view("V20").ravel()
            offset = end
    if offset != total:
        raise ValueError("Pair-count mismatch during collision audit")
    raw = keys.view("V24").reshape(-1)
    raw.sort()
    duplicates = int(np.count_nonzero(raw[:-1] == raw[1:]))
    if duplicates:
        raise ValueError(f"Repeated canonical function/input keys: {duplicates}")
    return {"labelled_pairs": total, "unique_labelled_pairs": total,
            "repeated_keys_within_or_between_partitions": duplicates}


def verify(root, base):
    """Check that this sealed supplement belongs to the exact requested base manifest."""
    m = json.loads((root / "manifest.json").read_text())
    if m["status"] != "complete" or m["version"] != VERSION or m["base_manifest_sha256"] != data.checksum(base / "manifest.json"):
        raise ValueError("Unsealed or incorrectly bound composition supplement")
    files = {f"{part}.{k}.npy" for part in data.ORDER for k in ("x", "y")}
    if set(m["checksums"]) != files:
        raise ValueError("Unexpected files in supplement manifest")
    for name, expected in m["checksums"].items():
        if data.checksum(root / name) != expected:
            raise ValueError(f"Supplement checksum mismatch on {name}")
    return m


def generate(base, output, seed=20261205, chunk=8192):
    if chunk < 1:
        raise ValueError("Positive chunk size required")
    base = base.resolve()
    existing = data.verify(base)
    if existing.get("corpus_id") != composed.CORPUS:
        raise ValueError("Expected the sealed composition corpus")
    functions = data.catalogue()
    saved = json.loads((base / "functions.evaluator.json").read_text())
    if len(saved) != len(functions) or any(
        f["id"] != i or f["canonical_source"] != fn.identifier or tuple(f["witness"]) != tuple(w) or f["minimum_depth"] != depth
        for i, (f, (fn, (depth, w))) in enumerate(zip(saved, functions, strict=True))
    ):
        raise ValueError("Evaluator catalogue differs from sealed functions")
    root = new_run(output)
    counts = existing["counts"]
    sources = [Path(__file__), Path(composed.__file__), Path(semantics.__file__), Path(data.__file__)]
    m = {"version": VERSION, "status": "generating", "seed": seed,
         "base": str(base), "base_manifest_sha256": data.checksum(base / "manifest.json"),
         "base_corpus_id": existing["corpus_id"], "counts": counts, "chunk_size": chunk,
         "generator_sources_sha256": {p.name: data.checksum(p) for p in sources},
         "sampler_seeds": {p: seed_for(VERSION, seed, p) for p in data.ORDER},
         "array_schema": "Each partition.x.npy and partition.y.npy is uint8 [n,20], raw values 0..99, aligned to the base episode index.",
         "train_schema": "Four original support pairs, one fresh query from the supplement.",
         "evaluation_schema": "Three original support pairs followed by the fresh fourth support. All three original queries stay in base slots 3:6.",
         "learner_fields": ["x", "y"], "generation_order": [], "checksums": {}}
    write_json(root / "manifest.json", m)
    try:
        witness = composed.witness_tables(functions)
        for part in data.ORDER:
            write_and_verify(base, root, part, counts[part], m["sampler_seeds"][part], functions, witness, chunk)
            m["generation_order"].append(part)
            for key in ("x", "y"):
                name = f"{part}.{key}.npy"
                m["checksums"][name] = data.checksum(root / name)
            print(f"{part}: verified {counts[part]} new pairs", flush=True)
        m["audit"] = {**audit_collisions(base, root, counts), "added_outputs_replayed": sum(counts.values()),
                      "base_pairs": existing["audit"]["labelled_pairs"]}
        m["status"] = "complete"
        write_json(root / "manifest.json", m)
        verify(root, base)
    except BaseException as exc:
        m.update(status="failed", failure=repr(exc))
        write_json(root / "manifest.json", m)
        raise
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--chunk-size", type=int, default=8192)
    args = parser.parse_args()
    print(json.dumps(generate(args.base, args.output, args.seed, args.chunk_size)["audit"]))
