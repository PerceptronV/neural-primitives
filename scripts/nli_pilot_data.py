"""Build the common, leakage-checked Comp-I pilot corpus on the CPU."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch


REVISION = "2edac827b21bfa02513bc9445aa3eba76dddf9cc"
LENGTH = 10
PAIRS = 5
SPLITS = {"train": (1, 16_384), **{f"d{i}": (i, 192) for i in range(1, 5)}}
SEEDS = {name: 2026120500 + i for i, name in enumerate(SPLITS)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_release(root):
    rel = "src/benchmarks/text_domains/comp.py"
    src = root / rel
    committed = subprocess.check_output(["git", "-C", str(root), "show", f"{REVISION}:{rel}"])
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION or src.read_bytes() != committed:
        raise ValueError("Comp-I source does not match the pinned release")
    spec = importlib.util.spec_from_file_location("pilot_release_comp", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, src


def catalogue(release):
    # Each primitive is a positional permutation. Compose its independently
    # specified indexing map, then verify the entire corpus by upstream execution.
    maps = {
        ("shift", 1): [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],
        ("reverse", None): list(range(9, -1, -1)),
        ("interleave", None): [0, 5, 1, 6, 2, 7, 3, 8, 4, 9],
        ("deinterleave", None): [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],
        ("swap_adjacent", None): [1, 0, 3, 2, 5, 4, 7, 6, 9, 8],
        ("swap_halves", None): [5, 6, 7, 8, 9, 0, 1, 2, 3, 4],
    }
    assert set(maps) == set(release.COMP_PRIMS)
    by_depth = release.build_comp_by_depth(4, seq_len=LENGTH)
    permutations, witnesses, groups = [], [], {}
    for depth, seqs in sorted(by_depth.items()):
        groups[depth] = []
        for seq in seqs:
            perm = np.arange(LENGTH)
            for op in seq:
                perm = perm[maps[op]]
            groups[depth].append(len(permutations))
            permutations.append(perm)
            witnesses.append(seq)
    assert len({tuple(p) for p in permutations}) == len(permutations)
    return np.asarray(permutations), witnesses, groups


def build(release):
    perms, witnesses, groups = catalogue(release)
    seen, arrays, counts = set(), {}, {}
    canonical_input = np.arange(LENGTH, dtype=np.uint8)
    for name, (depth, n_tasks) in SPLITS.items():
        rng = np.random.Generator(np.random.PCG64(SEEDS[name]))
        ids = rng.choice(groups[depth], size=n_tasks).astype(np.int32)
        inputs = np.empty((n_tasks, PAIRS, LENGTH), dtype=np.uint8)
        retries = 0
        for row, function_id in enumerate(ids):
            for pair in range(PAIRS):
                while True:
                    values = rng.permutation(canonical_input)
                    key = (int(function_id), values.tobytes())
                    if key not in seen:
                        break
                    retries += 1
                inputs[row, pair] = values
                seen.add(key)
        outputs = np.take_along_axis(inputs, perms[ids, None, :], axis=-1)
        assert np.array_equal(np.sort(inputs, axis=-1), np.broadcast_to(canonical_input, inputs.shape))
        for fid in np.unique(ids):
            mask = ids == fid
            expected = torch.from_numpy(inputs[mask].reshape(-1, LENGTH))
            for op in witnesses[fid]:
                expected = release._apply_prim(expected, op)
            assert np.array_equal(expected.numpy().reshape(-1, PAIRS, LENGTH), outputs[mask])
        arrays.update({f"{name}_x": inputs, f"{name}_y": outputs, f"{name}_function_id": ids})
        counts[name] = {"minimum_depth": depth, "episodes": n_tasks, "rejected_repeated_labelled_inputs": retries}
    assert len(seen) == PAIRS * sum(count for _, count in SPLITS.values())
    return arrays, counts, witnesses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    release, source = load_release(args.upstream.resolve())
    torch.set_num_threads(1)
    arrays, counts, witnesses = build(release)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sidecar = args.out.with_suffix(".json")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        archive, metadata = Path(tmp) / "dataset.npz", Path(tmp) / "metadata.json"
        np.savez_compressed(archive, **arrays)
        with np.load(archive, allow_pickle=False) as reloaded:
            assert set(reloaded.files) == set(arrays)
            assert all(np.array_equal(reloaded[k], v) for k, v in arrays.items())
        metadata.write_text(json.dumps({
            "release_commit": REVISION, "comp_py_sha256": digest(source), "builder_sha256": digest(Path(__file__)),
            "dataset_sha256": digest(archive), "seeds": SEEDS, "rng": "NumPy PCG64",
            "numpy_version": np.__version__, "torch_version": str(torch.__version__),
            "support_pairs": 4, "query_pairs": 1, "splits": counts,
            "function_witnesses_by_id": witnesses,
            "audit": "Every output matched upstream execution. Every function/input pair was unique across the full archive.",
        }, indent=2) + "\n")
        for new, target in [(archive, args.out), (metadata, sidecar)]:
            if target.exists() and target.read_bytes() != new.read_bytes():
                raise FileExistsError(f"Different data already exist at {target}")
        os.replace(metadata, sidecar)
        os.replace(archive, args.out)
    print(args.out, digest(args.out), counts)


if __name__ == "__main__":
    main()
