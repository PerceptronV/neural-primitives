"""Evaluate the complete matched generator and neural interpreter from raw I/O.

The model boundary takes only labelled support arrays and a query input.
Task identity, corpus identity and query targets are owned by the scorer.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .adaptive_words import Adaptive
from .boundary import Boundary
from .conditional import AddressGenerator
from .layout_fit import fit_groups
from .missing_length import models
from .rotation import SIZE
from .rotation_search import Search
from .segments import Emitter
from .support_layouts import observations
from .support_scale import LocalGenerator


class Learner:
    def __init__(self, root, device):
        self.layout = models(root, device)
        self.emit = Emitter(self.layout, root / "expanded-predicates/predicates.pt")
        self.local = LocalGenerator(self.emit)
        self.address = AddressGenerator(self.emit)
        self.boundary = Boundary(self.layout)
        self.adaptive = Adaptive(self.emit)
        self.dense = Search(self.layout.net, self.layout.zeros, 32768)

    def predict(self, support, query, extra_code):
        xs = [x[x < 256].astype(int) for x in support[:, 0]]
        ys = [y[y < 256].tolist() for y in support[:, 1]]
        same = [k for k, v in enumerate(xs) if len(v) == len(query)]
        if not same:
            groups = [[] for _ in range(SIZE + 1)]
            for x, y in observations(support):
                groups[x.shape[1]].append((0, x, y))
            profile = fit_groups(self.layout.net, groups, 1)[:3]
            fitted = self.boundary.generate(profile, 0, len(query))
            if fitted is not None:
                return self.boundary.execute(fitted[1], query), "length-transfer"
        code = self.local.generate([xs[k] for k in same], [ys[k] for k in same])
        if code is not None:
            return self.local.execute(code, query), "local"
        pred, detail = self.address.generate(xs, ys, query)
        if detail is not None:
            return pred, "address"
        if len(same) >= 4 and len(support) > 3:
            if not extra_code:
                extra_code.append(self.adaptive.generate(xs[3:], ys[3:]))
            fit = extra_code[0]
            if fit is not None and all(
                self.adaptive.execute(fit[1], v) == w for v, w in zip(xs[:3], ys[:3])
            ):
                pred = self.adaptive.execute(fit[1], query)
                if pred is not None:
                    return pred, "adaptive"
        code = self.emit.generate(xs[:99], ys[:99])
        if code is not None:
            return self.emit.execute(code, query), "emission"
        code = self.layout.generate(xs[:11], ys[:11])
        if code.support_errors == 0:
            pred = self.layout.execute(code, query)
            if pred is not None:
                return pred, "layout"
        return self.dense.execute(self.dense.generate(xs[:11], ys[:11]), query), "dense"


@torch.inference_mode()
def evaluate(root, pool, out, budget, device):
    torch.set_num_threads(2)
    model = Learner(root, device)
    out.mkdir(exist_ok=False)
    for d in ("brainfuck", "mlmp"):
        manifest = json.loads((pool / (d + ".json")).read_text())
        extra = np.load(pool / (d + ".npy"), mmap_mode="r")
        ids = np.load(root / "data" / f"{d}-dev-ids.npy")
        arr = np.load(root / "data" / f"{d}-dev.npy", mmap_mode="r")
        total = correct = 0
        with (out / (d + ".jsonl")).open("x", buffering=1) as f:
            for k, r in enumerate(manifest):
                task = arr[np.flatnonzero(ids == r["task"])[0]]
                bank = extra[k, : min(budget - 3, r["accepted"])]
                cache = []
                for q in range(4):
                    support = np.concatenate((np.delete(task, q, axis=0), bank))
                    x = task[q, 0]
                    x = x[x < 256].astype(int)
                    pred, route = model.predict(support, x, cache)
                    y = task[q, 1]
                    y = y[y < 256].tolist()
                    total += 1
                    correct += pred == y
                    f.write(
                        json.dumps(
                            {
                                "task": r["task"],
                                "fold": q,
                                "supports": len(support),
                                "route": route,
                                "predicted": pred,
                                "expected": y,
                            }
                        )
                        + "\n"
                    )
        print(d, correct, total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pool", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--supports", type=int, default=1027)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    evaluate(a.root, a.pool, a.output, a.supports, a.device)
