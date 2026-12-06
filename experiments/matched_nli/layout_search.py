"""Infer a reusable addressing program and substitute its shared word/state parameters.

The generator ranks layouts using support inputs and outputs. The interpreter
replays the generated instructions on a new query with learned state updates.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .rotation import RINGS, SIZE, Transducer, angle
from .rotation_search import Search


@dataclass
class LayoutCode:
    layout: int
    substitutions: dict
    support_errors: int
    changes: int


class LayoutGenerator:
    def __init__(self, net, zeros, layouts):
        self.net = net
        self.zeros = zeros
        z = np.load(layouts)
        self.lens = z["length"]
        self.modes = z["mode"]
        self.cmd = z["commands"]
        self.quality = z["quality"]
        self.phase = angle(net.transition).detach().cpu().numpy()
        self.startphase = angle(net.initial).detach().cpu().numpy()
        self.sense = angle(net.sense).detach().cpu().numpy()
        self.nearest = []
        self.decode = []
        grid = np.arange(65536) / 65536
        for m, r in enumerate(RINGS):
            for weights, lut in ((net.initial, self.nearest), (net.readout, self.decode)):
                pos = angle(weights[m, :r]).detach().cpu().numpy() % 1
                order = np.argsort(pos)
                s = pos[order]
                up = np.searchsorted(s, grid) % r
                lo = (up - 1) % r
                lut.append(order[np.where((grid - s[lo]) % 1 < (s[up] - grid) % 1, lo, up)])
        self.nearest = np.stack(self.nearest)
        self.decode = np.stack(self.decode)
        self.raw_starts = self.decode[np.arange(2)[:, None], self.bins(self.startphase)]
        self.id_for_raw = np.stack([self.nearest[m, self.bins(self.sense[m])] for m in range(2)])
        self._all = np.arange(len(self.lens))

    @staticmethod
    def bins(ph):
        return np.rint(ph * 65536).astype(np.int32) % 65536

    def inputs(self, x):
        return np.pad(np.asarray(x, np.int64), (0, SIZE + 1 - len(x)), constant_values=256)

    def shortlist(self, xs, ys, limit=40):
        score = np.zeros(len(self.lens))
        for x, y in zip(xs, ys):
            n = len(x)
            l = len(y)
            mode = self.modes[:, n, None]
            lengths = self.lens[:, n]
            score += (
                np.where(lengths == l, 4.0, -2.0)
                - np.minimum(np.abs(lengths.astype(int) - l), 8) * 0.15
            )
            score -= 10 * (lengths < 0)
            if not l:
                continue
            c = self.cmd[:, n, :l]
            inp = self.inputs(x)[c[:, :, 0]]
            phi = self.phase[mode, c[:, :, 1], inp] + self.startphase[mode, c[:, :, 2]]
            pred = self.decode[mode, self.bins(phi)]
            ok = np.arange(l)[None] < lengths[:, None]
            delta = (np.asarray(y)[None] - pred) % np.array(RINGS)[mode]
            score += 4 * ((delta == 0) & ok).sum(1) / l
            if l > 1:
                score += 2 * ((delta[:, 1:] == delta[:, :-1]) & ok[:, 1:]).sum(1) / (l - 1)
            score += 0.15 * self.quality[:, n]
        best = np.argpartition(score, -limit)[-limit:]
        return best[np.argsort(-score[best], kind="stable")]

    def substitute(self, layout, xs, ys):
        groups = {}
        errors = 0
        for x, y in zip(xs, ys):
            n = len(x)
            m = int(self.modes[layout, n])
            length = int(self.lens[layout, n])
            errors += abs(length - len(y)) if length >= 0 else 32
            inp = self.inputs(x)
            for v, (addr, op, start) in zip(y, self.cmd[layout, n, : max(0, length)]):
                groups.setdefault((m, int(op), int(start)), []).append((int(inp[addr]), v))
        new = {}
        changes = 0
        cost = 0.0
        for (m, op, old), pairs in groups.items():
            args, y = np.asarray(pairs).T
            r = RINGS[m]
            valid = y < r
            errors += int((~valid).sum())
            if not valid.any():
                continue
            args = args[valid]
            y = y[valid]
            offsets = self.nearest[m, self.bins(self.sense[m, y, None] - self.phase[m, :, args])]
            # Rows are observed emissions, columns are possible replacement
            # instruction words. All possible initial states are inferred by
            # undoing the learned rotation on a support (including byte zero).
            best = (-1, -1e9)
            word = op
            start = old
            for row in np.unique(offsets, axis=0):
                hits = (offsets == row).sum(0)
                preserve = (row == old).astype(float) * 1.4 + (np.arange(len(row)) == op) * 2.4
                simplicity = -0.001 * np.arange(len(row))
                rank = hits * 20 + preserve + simplicity
                ix = int(rank.argmax())
                val = (int(hits[ix]), float((preserve + simplicity)[ix]))
                if val > best:
                    best = val
                    word = ix
                    start = int(row[ix])
            errors += len(args) - best[0]
            if word != op or start != old:
                changes += int(word != op) + int(start != old)
                new[m, op, old] = (word, start)
                cost += 0.8 + (word != op) * 0.5
        return LayoutCode(int(layout), new, int(errors), changes), cost

    def generate(self, xs, ys):
        best = None
        score = None
        for k in self.shortlist(xs, ys):
            candidate, cost = self.substitute(k, xs, ys)
            value = (candidate.support_errors, cost)
            if score is None or value < score:
                best, score = candidate, value
                if score == (0, 0):
                    break
        return best

    def execute(self, code, x):
        n = len(x)
        m = int(self.modes[code.layout, n])
        l = int(self.lens[code.layout, n])
        if l < 0:
            return None
        cmds = self.cmd[code.layout, n, :l]
        words = []
        starts = []
        args = []
        for addr, op, old in cmds:
            word, start = code.substitutions.get((m, int(op), int(old)), (op, old))
            words.append(word)
            starts.append(start)
            args.append(self.inputs(x)[addr])
        # Emit length through the same learned initial state and byte readout.
        words.append(self.zeros[m])
        starts.append(self.id_for_raw[m, l])
        args.append(256)
        to = lambda a: torch.as_tensor(
            np.asarray(a, dtype=np.int64), device=self.net.initial.device
        )
        pred = self.net.execute(
            to([m] * len(words)), to(starts), to(words)[:, None], to(args)[:, None]
        ).tolist()
        return pred[:-1] if pred[-1] == len(pred) - 1 else None


@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    ck = torch.load(a.model, map_location=a.device, weights_only=True)
    net = Transducer(ck["vocab"]).to(a.device).eval()
    net.load_state_dict(ck["weights"])
    g = LayoutGenerator(net, ck["zeros"], a.layouts)
    dense = Search(net, ck["zeros"], a.beam)
    a.output.mkdir(exist_ok=False)
    for domain in ("brainfuck", "mlmp"):
        arr = np.load(a.data / f"{domain}-dev.npy", mmap_mode="r")
        ids = np.load(a.data / f"{domain}-dev-ids.npy")
        keys = np.random.default_rng(490008).choice(np.unique(ids), a.programs, replace=False)
        count = fitted = exact = chosen = 0
        with (a.output / (domain + ".jsonl")).open("x", buffering=1) as f:
            for key in keys:
                task = arr[np.flatnonzero(ids == key)[0]]
                xx = [s[s < 256].astype(np.int64) for s in task[:, 0]]
                yy = [s[s < 256].tolist() for s in task[:, 1]]
                for q in range(4):
                    xs = [v for j, v in enumerate(xx) if j != q]
                    ys = [v for j, v in enumerate(yy) if j != q]
                    code = g.generate(xs, ys)
                    pred = g.execute(code, xx[q])
                    # Prefer the induced structural program if it reconstructs
                    # every support and is defined at the incoming input length.
                    use = code.support_errors == 0 and pred is not None
                    if use:
                        combined = pred
                        chosen += 1
                    else:
                        combined = dense.execute(dense.generate(xs, ys), xx[q])
                    count += 1
                    fitted += pred == yy[q]
                    exact += combined == yy[q]
                    f.write(
                        json.dumps(
                            {
                                "task": int(key),
                                "fold": q,
                                "target": yy[q],
                                "layout": pred,
                                "combined": combined,
                                "used_layout": use,
                                "support_errors": code.support_errors,
                                "layout_id": code.layout,
                            }
                        )
                        + "\n"
                    )
        print(domain, count, fitted, exact, chosen, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "model", "layouts", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--programs", type=int, default=64)
    p.add_argument("--beam", type=int, default=32768)
    a = p.parse_args()
    run(a)
