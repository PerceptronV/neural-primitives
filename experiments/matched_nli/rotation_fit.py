"""Fit both latent registers and the program prior on pooled training I/O."""

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .rotation import RINGS, SIZE, Transducer, circle


def lengths_library(data):
    # A read instruction can operate on a scalar list length as well as on
    # a list value. Derive common unary length responses from training I/O.
    patterns = Counter()
    for name in ("brainfuck", "mlmp"):
        a = np.load(data / f"{name}-train.npy", mmap_mode="r")
        ids = np.load(data / f"{name}-train-ids.npy")
        for first, n in zip(*np.unique(ids, return_index=True, return_counts=True)[1:]):
            xy = (a[first : first + n] < 256).sum(-1).reshape(-1, 2)
            if len(np.unique(xy[:, 0])) < 8:
                continue
            # Fill unobserved length values by nearest integer interpolation.
            points = []
            ys = []
            for l in np.unique(xy[:, 0]):
                outcomes = xy[xy[:, 0] == l, 1]
                points.append(l)
                ys.append(np.bincount(outcomes).argmax())
            table = np.rint(np.interp(np.arange(17), points, ys)).astype(int)
            patterns[tuple(table - table[0])] += 1
    return patterns.most_common(96)


def fit(data, probes, dest, device):
    torch.manual_seed(39041)
    torch.set_num_threads(2)
    z = np.load(probes / "effects.npz")
    with (probes / "sequences.pkl").open("rb") as f:
        ex = pickle.load(f)
    keep = 48
    model = Transducer(keep).to(device)
    maps = []
    tables = []
    oks = []
    zeros = []
    codes = []
    modes = []
    bias = []
    patterns = lengths_library(data)
    for mode, ring in enumerate(RINGS):
        ids = np.flatnonzero((z["rings"] == ring) & (z["coverage"][:, :ring].sum(1) >= 90))[
            : keep - 8
        ]
        lookup = np.full(len(z["rings"]) + 1, -1, np.int32)
        lookup[ids] = np.arange(len(ids))
        maps.append(lookup)
        table = np.zeros((keep, 257), dtype=np.int64)
        mask = np.zeros_like(table, dtype=bool)
        table[: len(ids), :256] = z["tables"][ids]
        mask[: len(ids), :256] = z["coverage"][ids]
        for j, (pat, _) in enumerate(patterns[:8], start=keep - 8):
            table[j, :17] = np.asarray(pat) % ring
            mask[j, :17] = True
        mask[:, 256] = True
        zero = int(np.argmin(np.count_nonzero(table[: len(ids)], axis=1)))
        zeros.append(zero)
        table[zero] = 0
        mask[zero] = True
        tables.append(table)
        oks.append(mask)
        for r, x, y, word in ex:
            if r != ring:
                continue
            seq = lookup[word]
            valid = (seq >= 0).all(1)
            if not valid.any():
                continue
            seq = seq[valid]
            ys = np.frombuffer(y, np.uint8)[valid]
            shifts = table[seq, x].sum(-1)
            starts = (ys.astype(np.int64) - shifts) % ring
            # Forward and reversed addresses are learned under the same prior.
            for oriented in (seq, seq[:, ::-1]):
                codes.append(np.pad(oriented, ((0, 0), (0, SIZE - len(x))), constant_values=zero))
                bias.extend(starts.tolist())
                modes.extend([mode] * len(seq))
    tt = torch.as_tensor(np.stack(tables), device=device)
    valid = torch.as_tensor(np.stack(oks), device=device)
    radii = torch.tensor(RINGS, device=device, dtype=torch.float32)
    gates = circle(tt / radii[:, None, None])
    alphabet = circle(torch.arange(256, device=device)[None] / radii[:, None])
    perm = torch.stack([F.pad(torch.randperm(r, device=device), (0, 256 - r)) for r in RINGS])
    init = alphabet.gather(1, perm[..., None].expand(-1, -1, 2))
    opt = torch.optim.Adam([model.transition, model.initial, model.readout, model.sense], lr=0.08)
    for _ in range(500):
        loss = F.mse_loss(model.transition[valid], gates[valid]) + F.mse_loss(model.initial, init)
        loss += F.mse_loss(model.readout, alphabet) + F.mse_loss(model.sense, alphabet)
        opt.zero_grad()
        loss.backward()
        opt.step()
    bodies = torch.as_tensor(np.concatenate(codes), device=device, dtype=torch.long)
    modes = torch.tensor(modes, device=device)
    bias = torch.tensor(bias, device=device)
    inv = torch.zeros_like(perm)
    for i, r in enumerate(RINGS):
        inv[i, perm[i, :r]] = torch.arange(r, device=device)
    bias = inv[modes, bias]
    opt = torch.optim.AdamW(
        [
            *model.recurrent.parameters(),
            *model.next.parameters(),
            *model.embedding.parameters(),
            *model.register.parameters(),
            *model.position.parameters(),
            model.initial_prior,
        ],
        lr=0.003,
    )
    for i in range(2400):
        sel = torch.randint(len(bodies), (384,), device=device)
        b = bodies[sel]
        m = modes[sel]
        loss = F.cross_entropy(
            model.logits(b, m).flatten(0, 1), b.flatten(), label_smoothing=0.0004
        )
        loss += F.cross_entropy(model.initial_prior[m], bias[sel])
        opt.zero_grad()
        loss.backward()
        opt.step()
    dest.mkdir(exist_ok=False)
    torch.save({"weights": model.state_dict(), "zeros": zeros, "vocab": keep}, dest / "model.pt")
    summary = {
        "code_rows": len(bodies),
        "circles": RINGS,
        "vocab": keep,
        "optimizer_updates": [500, 2400],
        "neutral": zeros,
    }
    (dest / "fit.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "probes", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    fit(a.data, a.probes, a.output, a.device)
