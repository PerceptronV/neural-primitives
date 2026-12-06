"""Measure layout capacity with known training identity on fresh native I/O."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .data import sampler
from .layout_search import LayoutCode, LayoutGenerator
from .probes import reference
from .rotation import Transducer


@torch.inference_mode()
def run(root, out):
    seed = 336490
    ck = torch.load(root / "rotation-v1/model.pt", weights_only=True, map_location="cpu")
    net = Transducer(ck["vocab"])
    net.load_state_dict(ck["weights"])
    g = LayoutGenerator(net, ck["zeros"], root / "layouts/layouts.npz")
    members = json.loads((root / "layouts/membership.json").read_text())
    report = {}
    for domain in ("brainfuck", "mlmp"):
        bank = json.loads((root / "data" / f"{domain}-programs.json").read_text())
        rng = np.random.default_rng(seed)
        assigned = [(i, k) for i, (d, k) in enumerate(members) if d == domain]
        selected = rng.choice(len(assigned), min(768, len(assigned)), replace=False)
        tally = np.zeros(4, int)
        by_op = {}
        for j in selected:
            layout, k = assigned[j]
            row = bank[k]
            code = LayoutCode(layout, {}, 0, 0)
            if domain == "mlmp":
                pairs = sampler().sample(row["source"], random.Random(seed + k))
            else:
                x = np.random.default_rng(seed + k).integers(256, size=(4, 16), dtype=np.uint8)
                pairs = list(zip(x, reference(domain, row, x)))
            for x, y in pairs:
                pred = g.execute(code, x)
                counts = np.array(
                    [
                        1,
                        int(pred == list(y)),
                        int(pred is not None and len(pred) == len(y)),
                        int(pred is None),
                    ]
                )
                tally += counts
                op = ",".join(row.get("operators", [])) or "byte"
                by_op[op] = by_op.get(op, np.zeros(4, int)) + counts
        report[domain] = {
            "columns": ["queries", "correct", "right_length", "undefined"],
            "counts": tally.tolist(),
            "by_operator": {k: v.tolist() for k, v in by_op.items()},
        }
    out.write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.root, a.out)
