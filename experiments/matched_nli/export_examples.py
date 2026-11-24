"""Export one labelled native quartet per synthesised MLMP training source."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import sampler


def export(data, output):
    rows = json.loads((data / "mlmp-programs.json").read_text())
    failures = json.loads((data / "mlmp-train-failures.json").read_text())
    ids = np.load(data / "mlmp-train-ids.npy")
    episodes = np.load(data / "mlmp-train.npy", mmap_mode="r")
    native = sampler()
    from src.data.sampler import _alarm

    tasks, first = np.unique(ids, return_index=True)
    if set(tasks) != {i for i, r in enumerate(rows) if r["split"] == "train"}:
        raise ValueError("The export requires a quartet for every training source")
    temporary = output.with_suffix(".partial")
    if output.exists():
        raise FileExistsError(output)
    with temporary.open("x") as f:
        for i, start in zip(tasks, first):
            task = rows[i]
            missed = {n for n, _ in failures.get(str(i), [])}
            episode = next(n for n in range(32) if n not in missed)
            seed = int(np.random.SeedSequence([724311, int(i), episode]).generate_state(1)[0])
            pairs = [(x[x < 256].tolist(), y[y < 256].tolist()) for x, y in episodes[start]]
            fn = native._compile(task["source"])
            for x, y in pairs:
                with _alarm(1):
                    if [v % 100 for v in fn(x)] != y:
                        raise ValueError(f"Native target mismatch for program {i}")
            record = {
                "program_id": int(i),
                "source": task["source"],
                "higher_order": task["operators"],
                "origin": task["origin"],
                "seed": seed,
                "pairs": pairs,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    export(a.data, a.output)
