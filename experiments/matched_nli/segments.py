"""Generate short programs that emit a concatenation of transformed list views."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .layout_search import LayoutGenerator
from .mask import PredicateLexicon
from .rotation import RINGS, Transducer


@dataclass(frozen=True)
class View:
    kind: str
    param: int
    reverse: bool = False


@dataclass
class Emission:
    view: View
    mode: int
    word: int
    start: int


class Emitter:
    def __init__(self, layout, predicates):
        self.g = layout
        self.bias = layout.net.initial_prior.detach().log_softmax(-1).cpu().numpy()
        ck = torch.load(predicates, map_location="cpu", weights_only=True)
        net = PredicateLexicon(ck["values"], ck["positions"])
        net.load_state_dict(ck["weights"])
        self.val = net.value_mask().detach().numpy()
        self.pos = net.position_mask().detach().numpy()
        self.views = [View("all", 0), View("all", 0, True), View("len", 0)]
        for rev in (False, True):
            self.views.extend(View("value", i, rev) for i in range(len(self.val)))
            self.views.extend(View("pos", i, rev) for i in range(len(self.pos)))
            for i in range(1, 17):
                for tag in ("prefix", "suffix", "skip", "lastless", "at", "end"):
                    self.views.append(View(tag, i, rev))
        self.inverse = []
        for m, r in enumerate(RINGS):
            # Required latent initial instruction for each (argument, target,
            # word) triple, using only the trained encoder and action weights.
            z = self.g.sense[m, None, :, None] - self.g.phase[m].T[:, None, :]
            self.inverse.append(self.g.nearest[m, self.g.bins(z)].astype(np.uint8))
        self.views = tuple(self.views)

    def read(self, v, raw):
        x = np.asarray(raw, dtype=np.int64)
        if v.reverse:
            x = x[::-1]
        k = v.param
        if v.kind == "all":
            return x
        if v.kind == "len":
            return np.array([len(x)])
        if v.kind == "const":
            return np.array([256])
        if v.kind == "value":
            return x[self.val[k, x]]
        if v.kind == "pos":
            return x[self.pos[k, len(x), : len(x)]]
        if v.kind == "prefix":
            return x[:k]
        if v.kind == "suffix":
            return x[-k:]
        if v.kind == "skip":
            return x[k:]
        if v.kind == "lastless":
            return x[:-k]
        if v.kind == "at":
            return x[k - 1 : k]
        if v.kind == "end":
            return x[len(x) - k : len(x) - k + 1] if k <= len(x) else x[:0]
        raise ValueError(v)

    def scaffold(self, xs):
        views = []
        unique = set()
        for i, v in enumerate(self.views):
            read = [self.read(v, x) for x in xs]
            lengths = np.array([len(a) for a in read], np.int16)
            if not lengths.any():
                continue
            key = tuple(bytes(a.astype(np.uint8)) for a in read)
            if key in unique:
                continue
            unique.add(key)
            row = np.repeat(np.arange(len(xs)), lengths)
            offset = np.concatenate([np.arange(len(a)) for a in read])
            args = np.concatenate(read)
            cost = 1.1 + (0.18 if v.reverse else 0) + (0.35 if v.kind not in ("all", "len") else 0)
            views.append((v, lengths, row, offset, args, cost))
        return views

    def transform(self, args, labels):
        maximum = int(labels.max())
        best = None
        for m, r in enumerate(RINGS):
            if maximum >= r:
                continue
            start = self.inverse[m][args[0], labels[0]]
            # Most proposed segments disagree within the first few events.
            probe = np.unique(np.linspace(0, len(args) - 1, min(6, len(args)), dtype=int))
            possible = (self.inverse[m][args[probe], labels[probe]] == start).all(0)
            avail = np.flatnonzero(possible)
            if not len(avail):
                continue
            actual = self.inverse[m][args[:, None], labels[:, None], avail[None, :]]
            avail = avail[(actual == start[avail]).all(0)]
            if not len(avail):
                continue
            ranks = self.bias[m, start[avail]] - 0.03 * avail
            k = int(ranks.argmax())
            w = avail[k]
            score = float(ranks[k])
            if best is None or score > best[0]:
                best = (score, m, int(w), int(start[w]))
        return best

    def generate(self, xs, ys, max_states=48):
        lengths = np.array([len(y) for y in ys], np.int16)
        if not lengths.any():
            return []
        truth = np.zeros((len(ys), 33), np.int16)
        for i, y in enumerate(ys):
            truth[i, : len(y)] = y
        views = self.scaffold(xs)
        frontier = [(0.0, np.zeros(len(xs), np.int16), [])]
        seen = {}
        visited = 0
        for _ in range(12):
            following = {}
            terminal = []
            for cost, offset, path in frontier:
                visited += 1

                def add(
                    nxt, cmd, price, cost=cost, path=path, terminal=terminal, following=following
                ):
                    new = cost + price
                    key = nxt.tobytes()
                    if seen.get(key, 1e8) <= new:
                        return
                    seen[key] = new
                    item = (new, nxt, path + [cmd])
                    if np.array_equal(nxt, lengths):
                        terminal.append(item)
                    else:
                        following[key] = item

                if (offset < lengths).all():
                    nextvals = truth[np.arange(len(xs)), offset]
                    if (nextvals == nextvals[0]).all():
                        value = int(nextvals[0])
                        m = int(value >= 100)
                        add(
                            offset + 1,
                            Emission(
                                View("const", 0),
                                m,
                                self.g.zeros[m],
                                int(self.g.id_for_raw[m, value]),
                            ),
                            1.05,
                        )
                for v, advance, rows, within, args, penalty in views:
                    end = offset + advance
                    if (end > lengths).any():
                        continue
                    if seen.get(end.tobytes(), 1e8) < cost + penalty:
                        continue
                    labels = truth[rows, offset[rows] + within]
                    match = self.transform(args, labels)
                    if match is None:
                        continue
                    prior, m, w, start = match
                    add(end, Emission(v, m, w, start), penalty - 0.02 * prior)
            if terminal:
                return min(terminal, key=lambda v: v[0])[2]
            if not following or visited >= max_states:
                break
            frontier = sorted(
                following.values(), key=lambda v: v[0] + 0.35 * (lengths - v[1]).mean()
            )[:6]
        return None

    def execute(self, program, x):
        mode = []
        starts = []
        words = []
        arguments = []
        for cmd in program:
            args = self.read(cmd.view, x)
            n = len(args)
            mode.extend([cmd.mode] * n)
            starts.extend([cmd.start] * n)
            words.extend([cmd.word] * n)
            arguments.extend(args.tolist())
        if len(mode) > 32:
            return None
        if not mode:
            return []
        to = lambda a: torch.tensor(a, device=self.g.net.initial.device)
        return self.g.net.execute(
            to(mode), to(starts), to(words)[:, None], to(arguments)[:, None]
        ).tolist()


@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    ck = torch.load(a.model, map_location=a.device, weights_only=True)
    net = Transducer(ck["vocab"]).to(a.device)
    net.load_state_dict(ck["weights"])
    g = LayoutGenerator(net, ck["zeros"], a.layouts)
    emitter = Emitter(g, a.predicates)
    a.output.mkdir(exist_ok=False)
    for d in ("brainfuck", "mlmp"):
        rows = [json.loads(l) for l in (a.baseline / (d + ".jsonl")).read_text().splitlines()]
        arr = np.load(a.data / f"{d}-dev.npy", mmap_mode="r")
        ids = np.load(a.data / f"{d}-dev-ids.npy")
        stats = {"total": 0, "found": 0, "segment_exact": 0, "combined": 0, "base": 0}
        with (a.output / (d + ".jsonl")).open("x", buffering=1) as f:
            for record in rows:
                i = record["task"]
                q = record["fold"]
                task = arr[np.flatnonzero(ids == i)[0]]
                x = [s[s < 256].astype(np.int64) for s in task[:, 0]]
                y = [s[s < 256].tolist() for s in task[:, 1]]
                assert y[q] == record["target"]
                code = emitter.generate(
                    [v for j, v in enumerate(x) if j != q], [v for j, v in enumerate(y) if j != q]
                )
                pred = emitter.execute(code, x[q]) if code is not None else None
                combined = pred if pred is not None else record["combined"]
                stats["total"] += 1
                stats["found"] += code is not None
                stats["segment_exact"] += pred == y[q]
                stats["combined"] += combined == y[q]
                stats["base"] += record["combined"] == y[q]
                f.write(
                    json.dumps(
                        {
                            "task": i,
                            "fold": q,
                            "expected": y[q],
                            "predicted": combined,
                            "segment": pred,
                            "commands": None
                            if code is None
                            else [vars(c) | {"view": vars(c.view)} for c in code],
                        }
                    )
                    + "\n"
                )
        print(d, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "model", "layouts", "predicates", "baseline", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda:0")
    run(p.parse_args())
