"""Learn reusable predicate words from pooled, black-box list observations."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PredicateLexicon(nn.Module):
    def __init__(self, values, positions):
        super().__init__()
        self.value = nn.Embedding(values, 257)
        self.position = nn.Embedding(positions, 17 * 16)

    def value_mask(self):
        return self.value.weight > 0

    def position_mask(self):
        return self.position.weight.reshape(-1, 17, 16) > 0


def alignment(x, y):
    k = 0
    retained = np.zeros(len(x), bool)
    for v in y:
        while k < len(x) and x[k] != v:
            k += 1
        if k == len(x):
            return None
        retained[k] = True
        k += 1
    return retained


def learn(data, out):
    value = Counter()
    positions = Counter()
    total = 0
    admitted = 0
    for d in ("brainfuck", "mlmp"):
        arr = np.load(data / f"{d}-train.npy", mmap_mode="r")
        ids = np.load(data / f"{d}-train-ids.npy")
        first, n = np.unique(ids, return_index=True, return_counts=True)[1:]
        for i, count in zip(first, n):
            total += 1
            group = arr[i : i + count].reshape(-1, 2, 33)
            for reverse in (False, True):
                val = np.zeros((256, 2), int)
                pos = np.zeros((17, 16, 2), int)
                matched = 0
                for x, y in group:
                    x = x[x < 256]
                    y = y[y < 256]
                    if reverse:
                        x = x[::-1]
                    hit = alignment(x, y)
                    if hit is None:
                        continue
                    matched += 1
                    np.add.at(val, (x, hit.astype(int)), 1)
                    np.add.at(pos, (len(x), np.arange(len(x)), hit.astype(int)), 1)
                if matched < 0.95 * len(group):
                    continue
                admitted += 1
                for table, bank in ((val, value), (pos, positions)):
                    if table.max(-1).sum() < 0.985 * table.sum():
                        continue
                    keep = table[..., 1] >= table[..., 0]
                    if table.ndim == 2:
                        covered = table.sum(-1) > 0
                        if not covered.any():
                            continue
                        # Fill uncovered byte values from their closest observation.
                        keep = (
                            np.interp(np.arange(256), np.flatnonzero(covered), keep[covered]) >= 0.5
                        )
                        keep = np.r_[keep, False]
                    else:
                        # A never-seen length contributes an empty mask.
                        keep &= table.sum(-1) > 0
                    bank[np.packbits(keep).tobytes()] += 1
    full = np.ones(257, bool)
    full[-1] = False
    value[np.packbits(full).tobytes()] += 1
    positions[np.packbits(np.ones((17, 16), bool)).tobytes()] += 1

    def unpack(c, size):
        return np.stack(
            [np.unpackbits(np.frombuffer(k, np.uint8))[:size] for k, _ in c.most_common()]
        )

    yv = torch.from_numpy(unpack(value, 257)).float()
    yp = torch.from_numpy(unpack(positions, 272)).float()
    torch.manual_seed(362195)
    torch.set_num_threads(2)
    net = PredicateLexicon(len(yv), len(yp))
    opt = torch.optim.Adam(net.parameters(), lr=0.1)
    for _ in range(250):
        loss = F.binary_cross_entropy_with_logits(
            net.value.weight, yv
        ) + F.binary_cross_entropy_with_logits(net.position.weight, yp)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.equal(net.value_mask(), yv.bool()) and torch.equal(
        net.position_mask().flatten(1), yp.bool()
    )
    out.mkdir(exist_ok=False)
    torch.save(
        {"weights": net.state_dict(), "values": len(yv), "positions": len(yp)},
        out / "predicates.pt",
    )
    report = {
        "tasks": total,
        "admitted_orientations": admitted,
        "value_words": len(yv),
        "position_words": len(yp),
    }
    (out / "fit.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    learn(a.data, a.output)
