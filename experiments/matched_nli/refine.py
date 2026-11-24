"""Infer instructions by minimising support reconstruction with a frozen interpreter."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import PAD
from .model import MatchedNLI, objective
from .train import DOMAINS, arrange


def program_search(net, x, y, steps, lr=0.12):
    init = net.generator(x, y, False).detach().clamp_min(1e-9).log()
    theta = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    scores = theta.new_full((len(x),), torch.inf)
    best = theta.argmax(-1)
    for step in range(steps + 1):
        probs = theta.softmax(-1)
        words = F.one_hot(probs.argmax(-1), theta.shape[-1]).to(probs)
        code = probs + (words - probs).detach()
        pred = net.interpreter(code.repeat_interleave(x.shape[1], 0), x.flatten(0, 1))
        targ = y.flatten(0, 1)
        losses = F.nll_loss(pred.transpose(1, 2), targ, ignore_index=PAD, reduction="none").sum(
            -1
        ) / targ.ne(PAD).sum(-1)
        per = losses.reshape(len(x), x.shape[1]).mean(1)
        improve = per.detach() < scores
        scores = torch.minimum(scores, per.detach())
        best = torch.where(improve[:, None], words.argmax(-1), best)
        if step < steps:
            loss = per.mean() + 0.0002 * (theta - init).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return F.one_hot(best, theta.shape[-1]).to(theta).detach()


def run(data, weights, out, device):
    seed = 490008
    state = torch.load(weights, map_location=device, weights_only=True)
    net = MatchedNLI().to(device).eval()
    net.load_state_dict(state["weights"])
    net.requires_grad_(False)
    results = {}
    for d in DOMAINS:
        a = np.load(data / f"{d}-dev.npy", mmap_mode="r")
        ids = np.load(data / f"{d}-dev-ids.npy")
        unique = np.unique(ids)
        selected = np.random.default_rng(seed).choice(unique, min(128, len(unique)), replace=False)
        counts = {k: [0, 0, 0.0] for k in ("direct", "refined")}
        for start in range(0, len(selected), 8):
            indices = [np.flatnonzero(ids == k)[0] for k in selected[start : start + 8]]
            batch = np.repeat(a[indices], 4, 0)
            fold = np.tile(np.arange(4), len(indices))
            x, y, q, t = arrange(batch, fold, device)
            codes = program_search(net, x, y, 32)
            with torch.no_grad():
                for name, program in [("direct", net.generator(x, y, True)), ("refined", codes)]:
                    lp = net.interpreter(program, q)
                    good = ((lp.argmax(-1) == t) | (t == PAD)).all(-1)
                    counts[name][0] += int(good.sum())
                    counts[name][1] += len(t)
                    counts[name][2] += float(objective(lp, t)) * len(t)
        results[d] = counts
    out.write_text(json.dumps(results, indent=2))
    print(results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run(a.data, a.weights, a.output, a.device)
