"""Support-only program synthesis for the shared rotation interpreter."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .rotation import RINGS, SIZE, Transducer, angle


@dataclass
class InstructionString:
    mode: int
    view: int
    words: np.ndarray
    start: int
    hits: int
    logp: float


def args_for(x, j, view):
    seq = np.full(SIZE, 256, np.int64)
    n = len(x)
    if view in (0, 1):
        seq[:n] = x if view == 0 else x[::-1]
    elif view == 2:
        seq[0] = n
    elif view == 3:
        seq[0] = min(j, 255)
    elif view in (4, 5, 6, 7, 8, 9):
        pos = (j, n - j - 1, j - 1, j + 1, n - j, n - j - 2)[view - 4]
        if 0 <= pos < n:
            seq[0] = x[pos]
    else:
        pos = view - 10
        if pos >= SIZE:
            pos = n - 1 - (pos - SIZE)
        if 0 <= pos < n:
            seq[0] = x[pos]
    return seq


class Search:
    def __init__(self, net, zeros, width):
        self.net = net
        self.device = net.transition.device
        self.zeros = zeros
        self.body = []
        self.prior = []
        self.design = []
        self.sense = angle(net.sense).detach().cpu().numpy()
        self.bias = net.initial_prior.detach().log_softmax(-1).cpu().numpy()
        self.nearest = []
        self.gates = angle(net.transition).detach()
        for m, r in enumerate(RINGS):
            seq, lp = net.beam(m, width)
            self.body.append(seq.cpu().numpy())
            self.prior.append(lp.cpu().numpy().astype(np.float32) - math.log(4))
            mat = lp.new_zeros(len(seq), SIZE, net.vocab)
            mat.scatter_(2, seq[:, :, None], 1.0)
            self.design.append(mat.flatten(1))
            pos = angle(net.initial[m, :r]).detach().cpu().numpy() % 1
            order = pos.argsort()
            s = pos[order]
            grid = np.arange(65536) / 65536
            upper = np.searchsorted(s, grid) % r
            lower = (upper - 1) % r
            self.nearest.append(
                order[np.where((grid - s[lower]) % 1 < (s[upper] - grid) % 1, lower, upper)]
            )
        self.gate_np = self.gates.cpu().numpy()

    def dense_phases(self, xs):
        order = np.array([[args_for(x, 0, v) for x in xs] for v in (0, 1)])
        idx = torch.as_tensor(order, device=self.device)
        results = []
        for m in range(2):
            gate = self.gates[m][:, idx].permute(1, 2, 3, 0).reshape(2 * len(xs), -1)
            phases = (gate @ self.design[m].T).reshape(2, len(xs), -1)
            results.append(phases.cpu().numpy())
        return results

    def rank(self, m, y, phases, prior):
        if not len(y) or max(y) >= RINGS[m]:
            return None
        starts = self.nearest[m][
            np.rint((self.sense[m, y, None] - phases) * 65536).astype(np.int32) % 65536
        ]
        # First find any fully consistent string. Only use the noisy support
        # rule when the grammar has no such candidate.
        exact = (starts == starts[0]).all(0)
        if exact.any():
            ix = np.flatnonzero(exact)
            val = prior[ix] + self.bias[m, starts[0, ix]]
            k = val.argmax()
            return len(y), float(val[k]), ix[k], starts[0, ix[k]]
        best = None
        for s in starts:
            hits = (starts == s).sum(0)
            count = hits.max()
            ix = np.flatnonzero(hits == count)
            val = prior[ix] + self.bias[m, s[ix]]
            k = val.argmax()
            result = (int(count), float(val[k]), ix[k], s[ix[k]])
            if best is None or result[:2] > best[:2]:
                best = result
        return best

    def choose(self, xs, js, y, cache=None, select=None):
        best = None
        y = np.asarray(y, np.int64)

        def consider(r, m, view, words):
            nonlocal best
            if r and (best is None or r[:2] > (best.hits, best.logp)):
                hits, lp, k, start = r
                best = InstructionString(m, view, words[k], int(start), hits, lp)

        for m in range(2):
            if not len(y) or max(y) >= RINGS[m]:
                continue
            if cache is not None:
                for view in (0, 1):
                    phase = cache[m][view] if select is None else cache[m][view, select]
                    consider(self.rank(m, y, phase, self.prior[m]), m, view, self.body[m])
            # All unary programs use the exact same recurrent executor as dense
            # programs, with their trailing instructions set to the neutral word.
            views = list(range(2, 10 + 2 * SIZE))
            args = np.array([[args_for(x, j, v)[0] for v in views] for x, j in zip(xs, js)])
            phase = self.gate_np[m][:, args].transpose(1, 2, 0).reshape(len(y), -1)
            prior = np.full(phase.shape[1], -math.log(2 * phase.shape[1]), np.float32)
            r = self.rank(m, y, phase, prior)
            if r:
                hits, lp, k, start = r
                word = np.full(SIZE, self.zeros[m], np.int64)
                word[0] = k % self.net.vocab
                consider((hits, lp, 0, start), m, views[k // self.net.vocab], word[None])
        return best

    def generate(self, xs, ys):
        cache = self.dense_phases(xs)
        length = self.choose(xs, [0] * len(xs), [len(y) for y in ys], cache)
        flat = [(x, j, v) for x, y in zip(xs, ys) for j, v in enumerate(y)]
        global_rule = None
        if flat:
            xx, jj, yy = zip(*flat)
            global_rule = self.choose(xx, jj, yy)
        fields = []
        for j in range(32):
            keep = np.array([k for k, y in enumerate(ys) if j < len(y)], np.int64)
            # Accept a shared per-element transformation only if it explains
            # every support byte, across more observations than a single column.
            if global_rule and (
                len(keep) == 0 or global_rule.hits == len(flat) and len(flat) > len(keep)
            ):
                fields.append(global_rule)
            elif len(keep):
                fields.append(
                    self.choose(
                        [xs[k] for k in keep],
                        [j] * len(keep),
                        [ys[k][j] for k in keep],
                        cache,
                        keep,
                    )
                )
            else:
                fields.append(length)
        return length, fields

    def execute(self, program, query):
        p, fields = program
        commands = [p, *fields]
        args = np.stack([args_for(query, j, c.view) for j, c in zip([0, *range(32)], commands)])
        to = lambda v: torch.as_tensor(v, device=self.device)
        pred = (
            self.net.execute(
                to([c.mode for c in commands]),
                to([c.start for c in commands]),
                to(np.stack([c.words for c in commands])),
                to(args),
            )
            .cpu()
            .tolist()
        )
        # An invalid length is an explicit failed prediction.
        return None if pred[0] > 32 else pred[1 : 1 + pred[0]]


@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    state = torch.load(a.model, map_location=a.device, weights_only=True)
    net = Transducer(state["vocab"]).to(a.device).eval()
    net.load_state_dict(state["weights"])
    search = Search(net, state["zeros"], a.beam)
    a.output.mkdir(exist_ok=False)
    for domain in ("brainfuck", "mlmp"):
        arr = np.load(a.data / f"{domain}-dev.npy", mmap_mode="r")
        ids = np.load(a.data / f"{domain}-dev-ids.npy")
        rng = np.random.default_rng(490008)
        keys = rng.choice(np.unique(ids), a.programs, replace=False)
        count = correct = length = 0
        with (a.output / (domain + ".jsonl")).open("x", buffering=1) as f:
            for key in keys:
                task = arr[np.flatnonzero(ids == key)[0]]
                x = [s[s < 256].astype(np.int64) for s in task[:, 0]]
                y = [s[s < 256].tolist() for s in task[:, 1]]
                for k in range(min(4, len(task))):
                    keep = [j for j in range(len(task)) if j != k]
                    program = search.generate([x[j] for j in keep], [y[j] for j in keep])
                    pred = search.execute(program, x[k])
                    count += 1
                    correct += pred == y[k]
                    length += pred is not None and len(pred) == len(y[k])
                    f.write(
                        json.dumps(
                            {"task": int(key), "fold": k, "expected": y[k], "predicted": pred}
                        )
                        + "\n"
                    )
        print(domain, correct, count, "correct lengths", length, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "model", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--beam", type=int, default=32768)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--programs", type=int, default=128)
    run(p.parse_args())
