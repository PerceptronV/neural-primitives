"""Balanced pooled training. Domain identities exist only in the data scheduler."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import PAD
from .model import MatchedNLI, objective

DOMAINS = ("brainfuck", "mlmp")
FOLDS = np.array([[j for j in range(4) if j != i] for i in range(4)])


def arrange(arr, folds, device):
    a = np.arange(len(arr))
    sup = arr[a[:, None], FOLDS[folds]]
    parts = (sup[:, :, 0], sup[:, :, 1], arr[a, folds, 0], arr[a, folds, 1])
    return tuple(torch.as_tensor(v.astype(np.int64), device=device) for v in parts)


@torch.inference_mode()
def assess(net, sets, device, hard, limit=None):
    net.eval()
    res = {}
    for d, arr in zip(DOMAINS, sets):
        totals = np.zeros(3)
        # Development prefixes are a fixed random sample across programs.
        indices = np.random.default_rng(771014).permutation(len(arr))[:limit]
        for ix in np.array_split(indices, max(1, math.ceil(len(indices) / 32))):
            v = np.repeat(arr[ix], 4, axis=0)
            x, y, q, t = arrange(v, np.tile(np.arange(4), len(ix)), device)
            with torch.autocast("cuda", torch.bfloat16):
                pred = net(x, y, q, hard)
            top = pred.argmax(-1)
            good = ((top == t) | (t == PAD)).all(-1)
            totals += [int(good.sum()), len(t), float(objective(pred, t)) * len(t)]
        res[d] = {"correct": int(totals[0]), "total": int(totals[1]), "loss": totals[2] / totals[1]}
    net.train()
    return res


def run(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.output.mkdir(exist_ok=False)
    sets = {
        part: [np.load(a.data / f"{d}-{part}.npy", mmap_mode="r") for d in DOMAINS]
        for part in ("train", "dev")
    }
    net = MatchedNLI().to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=0.01)
    config = {
        "seed": a.seed,
        "updates": a.updates,
        "batch_per_domain": a.batch,
        "model": str(net),
        "training_shapes": [list(s.shape) for s in sets["train"]],
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
    }
    (a.output / "request.json").write_text(json.dumps(config, indent=2))
    start = time.monotonic()
    with (a.output / "metrics.jsonl").open("x", buffering=1) as log:
        for i in range(1, a.updates + 1):
            arr = np.concatenate([v[rng.integers(len(v), size=a.batch)] for v in sets["train"]])
            x, y, q, t = arrange(arr, rng.integers(4, size=len(arr)), a.device)
            hard = i > int(0.6 * a.updates)
            lr = (
                0.0006 * min(1, i / 200) * (0.1 + 0.9 * (1 + math.cos(math.pi * i / a.updates)) / 2)
            )
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", torch.bfloat16):
                probs = net(x, y, q, hard)
                loss = objective(probs, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if i == 1 or i % 100 == 0:
                row = {
                    "step": i,
                    "loss": float(loss.detach()),
                    "grad": float(grad),
                    "seconds": time.monotonic() - start,
                    "hard": hard,
                }
                if i == 1 or i % 500 == 0 or i == a.updates:
                    row["dev_hard"] = assess(net, sets["dev"], a.device, True, 128)
                    row["dev_soft"] = assess(net, sets["dev"], a.device, False, 128)
                    torch.save(
                        {"weights": net.state_dict(), "step": i, "config": config},
                        a.output / "checkpoint.tmp",
                    )
                    (a.output / "checkpoint.tmp").replace(a.output / "checkpoint.pt")
                print(json.dumps(row), file=log)
                (a.output / "status.tmp").write_text(json.dumps(row))
                (a.output / "status.tmp").replace(a.output / "status.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=724113)
    p.add_argument("--updates", type=int, default=6000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    run(p.parse_args())
