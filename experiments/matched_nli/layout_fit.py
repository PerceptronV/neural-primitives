"""Quantise training I/O into reusable latent addressing layouts."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .rotation import RINGS, SIZE, Transducer


def load(path):
    with path.open("rb") as f:
        while True:
            try:
                yield pickle.load(f)
            except EOFError:
                return


@torch.inference_mode()
def fit_groups(net, groups, K):
    device = net.initial.device
    gates = F.normalize(net.transition, dim=-1)
    sense = F.normalize(net.sense, dim=-1)
    initial = F.normalize(net.initial, dim=-1)
    # Each cell records an address, a learned operation and a starting state.
    V = net.vocab
    cmds = np.zeros((K, SIZE + 1, 32, 3), np.uint8)
    modes = np.zeros((K, SIZE + 1), np.uint8)
    lens = np.full((K, SIZE + 1), -1, np.int8)
    quality = np.zeros((K, SIZE + 1), np.float32)
    for n, rows in enumerate(groups):
        for offset in range(0, len(rows), 64):
            chunk = rows[offset : offset + 64]
            idx = []
            xx = []
            yy = []
            ms = []
            for k, x, ys in chunk:
                valid = [len(y) for y in ys if y is not None]
                if not valid:
                    continue
                m = int(np.bincount(valid).argmax())
                lens[k, n] = m
                if not m:
                    continue
                values = np.full((len(x), 32), -1, np.int16)
                for j, y in enumerate(ys):
                    if y is not None and len(y) == m:
                        values[j, :m] = list(y)
                idx.append(k)
                ms.append(m)
                yy.append(values)
                xx.append(x if n else np.full((len(x), 1), 256, np.int64))
            if not idx:
                continue
            L = max(ms)
            x = torch.tensor(np.stack(xx), device=device).long()
            y = torch.tensor(np.stack(yy)[:, :, :L], device=device).long()
            good = y >= 0
            best = torch.full((len(idx),), -torch.inf, device=device)
            for mode, ring in enumerate(RINGS):
                allowed = y.amax((1, 2)) < ring
                if not allowed.any():
                    continue
                # Correlate each recorded output field with every learned word
                # acting at every possible input position. The residual direction
                # specifies the latent initial state for that field.
                gt = gates[mode][:, x].permute(1, 2, 3, 0, 4).flatten(2, 3)
                target = sense[mode, y.clamp_min(0)] * good[..., None]
                re = (
                    target[..., 0].transpose(1, 2) @ gt[..., 0]
                    + target[..., 1].transpose(1, 2) @ gt[..., 1]
                )
                im = (
                    target[..., 1].transpose(1, 2) @ gt[..., 0]
                    - target[..., 0].transpose(1, 2) @ gt[..., 1]
                )
                coherence = (re.square() + im.square()).sqrt() / good.sum(1).clamp_min(1)[..., None]
                # Exact ties favour low-index (frequent) words.
                penalty = torch.arange(coherence.shape[-1], device=device) % V * 1e-6
                chosen = (coherence - penalty).argmax(-1, keepdim=True)
                avg = torch.stack(
                    [re.gather(-1, chosen).squeeze(-1), im.gather(-1, chosen).squeeze(-1)], -1
                )
                start = (avg @ initial[mode, :ring].T).argmax(-1)
                values = coherence.gather(-1, chosen).squeeze(-1)
                field = good.any(1)
                likelihood = (values * field).sum(1) / field.sum(1).clamp_min(1)
                likelihood = likelihood.masked_fill(~allowed, -torch.inf)
                use = likelihood > best
                pos = chosen.squeeze(-1) // V
                word = chosen.squeeze(-1) % V
                cmd = torch.stack([pos, word, start], -1).byte().cpu().numpy()
                for j in torch.nonzero(use).flatten().tolist():
                    k = idx[j]
                    m = ms[j]
                    modes[k, n] = mode
                    cmds[k, n, :m] = cmd[j, :m]
                    quality[k, n] = float(likelihood[j])
                best = torch.maximum(best, likelihood)
    return lens, modes, cmds, quality


@torch.inference_mode()
def fit(data, checkpoint, out, device):
    torch.set_num_threads(2)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    net = Transducer(state["vocab"]).to(device)
    net.load_state_dict(state["weights"])
    groups = [[] for _ in range(SIZE + 1)]
    names = []
    for domain in ("brainfuck", "mlmp"):
        for i, obs in load(data / (domain + ".pkl")):
            k = len(names)
            names.append((domain, i))
            for x, y in obs:
                groups[x.shape[1]].append((k, x, y))
    lens, modes, cmds, quality = fit_groups(net, groups, len(names))
    out.mkdir(exist_ok=False)
    np.savez_compressed(
        out / "layouts.npz", length=lens, mode=modes, commands=cmds, quality=quality
    )
    (out / "membership.json").write_text(json.dumps(names))
    print("training layouts", len(names), "length cells", int((lens >= 0).sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "model", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda:1")
    a = p.parse_args()
    fit(a.data, a.model, a.output, a.device)
