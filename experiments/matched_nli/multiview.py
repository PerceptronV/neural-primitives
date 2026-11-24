"""Matched multi-view training with independent same-program queries."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import PAD
from .model import MatchedNLI, objective
from .train import DOMAINS, assess


class Groups:
    def __init__(self, data, domain):
        self.bank = np.load(data / f"{domain}-train.npy", mmap_mode="r")
        ids = np.load(data / f"{domain}-train-ids.npy")
        self.starts, self.lengths = np.unique(ids, return_index=True, return_counts=True)[1:]
        if np.any(ids[1:] < ids[:-1]):
            raise ValueError("Expected adjacent rows for each program")
        if self.lengths.min() < 3:
            raise ValueError("Need three independent episodes per program")

    def sample(self, rng, number):
        idx = rng.integers(len(self.starts), size=number)
        n = self.lengths[idx]
        first = rng.integers(n)
        delta = rng.integers(1, n)
        second = (first + delta) % n
        # Select a third distinct offset uniformly.
        residual = rng.integers(n - 2)
        lo = np.minimum(first, second)
        hi = np.maximum(first, second)
        third = residual + (residual >= lo)
        third = third + (third >= hi)
        return self.bank[self.starts[idx, None] + np.stack((first, second, third), 1)]


def tensor(array, device):
    return torch.as_tensor(array.astype(np.int64), device=device)


@torch.inference_mode()
def evaluation(net, sets, device, shots):
    res = {}
    for d, arr in zip(DOMAINS, sets):
        indices = np.random.default_rng(771014).permutation(len(arr))[:128]
        hits = 0
        n = 0
        for chunk in np.array_split(indices, 8):
            selected = arr[chunk]
            for k in range(4):
                keep = [j for j in range(12) if j != k][:shots]
                support = tensor(selected[:, keep], device)
                query = tensor(selected[:, k], device)
                with torch.autocast("cuda", torch.bfloat16):
                    output = net(support[:, :, 0], support[:, :, 1], query[:, 0], True)
                hits += int(
                    ((output.argmax(-1) == query[:, 1]) | (query[:, 1] == PAD)).all(1).sum()
                )
                n += len(query)
        res[d] = [hits, n]
    return res


def run(a):
    a.output.mkdir(exist_ok=False)
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(a.seed)
    groups = [Groups(a.data, d) for d in DOMAINS]
    original = [np.load(a.original / f"{d}-dev.npy", mmap_mode="r") for d in DOMAINS]
    dev = [np.load(a.data / f"{d}-dev.npy", mmap_mode="r") for d in DOMAINS]
    spec = {"width": 128, "heads": 4, "slots": 12, "vocab": 128}
    model = MatchedNLI(**spec).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.01)
    (a.output / "request.json").write_text(
        json.dumps(
            {
                **spec,
                "updates": a.updates,
                "seed": a.seed,
                "per_domain": a.batch,
                "query_count": 4,
                "shots": [3, 7, 11],
            },
            indent=2,
        )
    )
    start = time.monotonic()
    with (a.output / "metrics.jsonl").open("x", buffering=1) as f:
        for step in range(1, a.updates + 1):
            b = np.concatenate([g.sample(rng, a.batch) for g in groups])
            shots = (3, 7, 11)[(step - 1) % 3]
            # Input order in native MLMP episodes may encode length strata.
            # Randomly select supports and queries in the same manner on both domains.
            perm = rng.permutation(12)
            s = tensor(b[:, 0, perm[:shots]], a.device)
            teach = tensor(b[:, 1, rng.permutation(12)[:11]], a.device)
            q = tensor(b[:, 2, rng.permutation(12)[:4]], a.device)
            lr = (
                0.0006
                * min(1, step / 400)
                * (0.15 + 0.85 * (1 + math.cos(math.pi * step / a.updates)) / 2)
            )
            for g in opt.param_groups:
                g["lr"] = lr
            hard = step >= a.updates // 3
            with torch.autocast("cuda", torch.bfloat16):
                code = model.generator(s[:, :, 0], s[:, :, 1], hard)
                teacher = model.generator(teach[:, :, 0], teach[:, :, 1], hard)
                # Two independent contexts must produce programs with compatible semantics.
                p = F.normalize((code @ model.interpreter.lexicon).flatten(1).float(), dim=-1)
                h = F.normalize((teacher @ model.interpreter.lexicon).flatten(1).float(), dim=-1)
                pair = p @ h.T / 0.12
                labels = torch.arange(len(b), device=a.device)
                align = (F.cross_entropy(pair, labels) + F.cross_entropy(pair.T, labels)) / 2
                codes = torch.cat(
                    (code[:, None].expand(-1, 3, -1, -1), teacher[:, None]), 1
                ).flatten(0, 1)
                pred = model.interpreter(codes, q[:, :, 0].flatten(0, 1))
                query_loss = objective(pred, q[:, :, 1].flatten(0, 1))
                loss = query_loss + 0.08 * align
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if step == 1 or step % 100 == 0:
                row = {
                    "step": step,
                    "loss": float(query_loss.detach()),
                    "align": float(align.detach()),
                    "seconds": time.monotonic() - start,
                }
                if step == 1 or step % 2000 == 0 or step == a.updates:
                    row["three"] = assess(model, original, a.device, True, 128)
                    row["eleven"] = evaluation(model, dev, a.device, 11)
                    torch.save(
                        {
                            "weights": model.state_dict(),
                            "spec": spec,
                            "step": step,
                            "optimizer": opt.state_dict(),
                        },
                        a.output / "checkpoint.tmp",
                    )
                    (a.output / "checkpoint.tmp").replace(a.output / "checkpoint.pt")
                f.write(json.dumps(row) + "\n")
                (a.output / "status.tmp").write_text(json.dumps(row))
                (a.output / "status.tmp").replace(a.output / "status.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--updates", type=int, default=24000)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--seed", type=int, default=724113)
    run(p.parse_args())
