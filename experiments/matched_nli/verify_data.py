"""Verify retained native targets, split memberships and balanced data expansion."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.brainfuck_nli.data import InputBytes
from experiments.self_play.executor import Brainfuck

from .data import sampler
from .expand import bf_signature


def audit_fingerprint(source):
    # A scheduling interruption is not a semantic exception. Fail loudly on
    # timeout in this independent verification instead of recording null.
    import random

    native = sampler()
    from src.data.sampler import _alarm

    fn = native._compile(source)
    rng = random.Random(713149)
    answers = []
    for size in list(range(16)) * 8:
        x = [rng.randint(0, 100) for _ in range(size)]
        try:
            with _alarm(1.0):
                y = fn(x)
            answer = (
                [i % 100 for i in y]
                if isinstance(y, list) and len(y) <= 15 and all(isinstance(i, int) for i in y)
                else None
            )
        except TimeoutError:
            raise
        except Exception:  # noqa: BLE001 - native invalid execution
            answer = None
        answers.append(answer)
    return hashlib.sha256(json.dumps(answers, separators=(",", ":")).encode()).hexdigest()


@lru_cache
def arrays(folder, domain, part):
    return np.load(Path(folder) / f"{domain}-{part}.npy", mmap_mode="r")


def replay(job):
    folder, domain, part, rowsource, first, count = job
    arr = arrays(folder, domain, part)
    fn = sampler()._compile(rowsource) if domain == "mlmp" else None
    machine = Brainfuck()
    total = 0
    for group in arr[first : first + count]:
        for xx, yy in group:
            x = xx[xx < 256].tolist()
            y = yy[yy < 256].tolist()
            if domain == "mlmp":
                truth = [int(v) % 100 for v in fn(x)]
            else:
                result = machine.execute(rowsource.encode(), InputBytes(x), 32)
                truth = result.output[: result.emitted].tolist()
            assert y == truth
            assert yy[len(y)] == 256 and np.all(yy[len(y) + 1 :] == 257)
            total += 1
    return total


def audit(root):
    original = root / "data"
    expanded = root / "expanded-data"
    result = {}
    for domain in ("brainfuck", "mlmp"):
        baseline = json.loads((original / f"{domain}-programs.json").read_text())
        rows = json.loads((expanded / f"{domain}-programs.json").read_text())
        assert rows[: len(baseline)] == baseline and len(rows) - len(baseline) == 4096
        assert all(r["split"] == "train" for r in rows[len(baseline) :])
        held = [r for r in rows if r["split"] != "train"]
        assert not {r["source"] for r in held} & {
            r["source"] for r in rows if r["split"] == "train"
        }
        new = rows[len(baseline) :]
        with ProcessPoolExecutor(12) as pool:
            if domain == "mlmp":
                original_keys = list(
                    pool.map(audit_fingerprint, [r["source"] for r in baseline], chunksize=32)
                )
                forbidden = set(original_keys)
                assert not {k for k, r in zip(original_keys, baseline) if r["split"] == "train"} & {
                    k for k, r in zip(original_keys, baseline) if r["split"] != "train"
                }
                rule = [
                    json.loads(l)["source"]
                    for l in (root / "rule/examples.jsonl").read_text().splitlines()
                ]
                forbidden.update(pool.map(audit_fingerprint, rule, chunksize=8))
                new_keys = list(
                    pool.map(audit_fingerprint, [r["source"] for r in new], chunksize=32)
                )
            else:
                forbidden = set(pool.map(bf_signature, baseline, chunksize=32))
                new_keys = list(pool.map(bf_signature, new, chunksize=32))
        assert len(set(new_keys)) == len(new) and not set(new_keys) & forbidden
        assert new_keys == [r["signature"] for r in new]
        records = {}
        for folder in (original, root / "data12"):
            for part in ("dev", "test"):
                ids = np.load(folder / f"{domain}-{part}-ids.npy")
                keys, idx, counts = np.unique(ids, return_index=True, return_counts=True)
                assert all(rows[i]["split"] == part for i in keys)
                assert np.all(np.diff(ids) >= 0)
                jobs = [
                    (str(folder), domain, part, rows[k]["source"], a, n)
                    for k, a, n in zip(keys, idx, counts)
                ]
                with ProcessPoolExecutor(12) as pool:
                    total = sum(pool.map(replay, jobs, chunksize=8))
                records[f"{folder.name}-{part}"] = {"reference_pairs": total, "programs": len(keys)}
        result[domain] = {"new_disjoint_programs": len(new), "replayed": records}
    (root / "data-verification.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
