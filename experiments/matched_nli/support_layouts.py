"""Fit neural layout observations using only the labelled support for each fold."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from .layout_fit import fit


def observations(support):
    lengths = (support[:, 0] < 256).sum(1)
    rows = []
    for length in np.unique(lengths):
        group = support[lengths == length]
        # Match the 32-example pooled training layout fitter. Repetition when
        # the context is short changes no empirical frequencies systematically.
        chosen = np.linspace(0, len(group), 32, endpoint=False).astype(int)
        xx = group[chosen, 0, :length].astype(np.uint8)
        yy = [y[y < 256].astype(np.uint8).tobytes() for y in group[chosen, 1]]
        rows.append((xx, yy))
    return rows


def prepare(root, pool, out, device):
    out.mkdir(exist_ok=False)
    for d in ("brainfuck", "mlmp"):
        manifest = json.loads((pool / (d + ".json")).read_text())
        extra = np.load(pool / (d + ".npy"), mmap_mode="r")
        ids = np.load(root / "data" / f"{d}-dev-ids.npy")
        arr = np.load(root / "data" / f"{d}-dev.npy", mmap_mode="r")
        with (out / (d + ".pkl")).open("xb") as f:
            for k, r in enumerate(manifest):
                task = arr[np.flatnonzero(ids == r["task"])[0]]
                for q in range(4):
                    support = np.concatenate(
                        (np.delete(task, q, axis=0), extra[k, : r["accepted"]])
                    )
                    pickle.dump((r["task"] * 4 + q, observations(support)), f, protocol=5)
    fit(out, root / "expanded-rotation/model.pt", out / "profiles", device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "pool", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    prepare(a.root, a.pool, a.out, a.device)
