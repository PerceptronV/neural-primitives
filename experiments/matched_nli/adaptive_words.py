"""Induce byte-indexed latent instruction tables from labelled support events."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .conditional import AddressGenerator, backwards, padded
from .missing_length import models
from .rotation import SIZE
from .segments import Emitter


class Adaptive:
    def __init__(self, emitter):
        self.e = emitter
        self.g = emitter.g
        self.views = AddressGenerator(emitter)

    def fit(self, args, lengths, labels):
        if not len(labels):
            return None
        candidate = self.e.transform(args, labels)
        if candidate is not None:
            _, m, w, start = candidate
            return 1.0, ("word", m, w, start)
        for kind, key in [("byte", args), ("size-byte", 257 * lengths + args)]:
            bins = int(key.max()) + 1
            lut = np.full(bins, -1, np.int16)
            lut[key] = labels
            if (lut[key] != labels).any():
                continue
            observed = lut >= 0
            if observed.sum() >= len(key) * 0.38:
                continue
            # The learnt table holds initial-state tokens, all emitted bytes
            # still pass through the recurrent neural interpreter.
            mode = int(labels.max() >= 100)
            indices = np.full(bins, -1, np.int16)
            indices[observed] = self.g.id_for_raw[mode, lut[observed]]
            cost = 2.0 + observed.sum() * 0.015 + (kind == "size-byte") * 0.4
            return cost, (kind, mode, self.g.zeros[mode], indices)
        return None

    def generate(self, xs, ys):
        raw = padded(xs)
        n = (raw < 256).sum(1)
        length = np.array([len(y) for y in ys])
        labels = np.full((len(ys), 33), -1, int)
        for r, y in enumerate(ys):
            labels[r, : len(y)] = y
        best = None
        seen = set()
        ar = np.arange(len(raw))
        for name, z, count in self.views.views(raw, include_degenerate=True):
            diff = length - count
            if diff.min() != diff.max() or diff[0] < 0 or diff[0] > 8:
                continue
            # A selected view can be empty on some or all supports.
            for rev in (False, True):
                values = backwards(z, count) if rev else z
                marker = values.tobytes() + count.tobytes()
                if marker in seen:
                    continue
                seen.add(marker)
                rr, jj = np.nonzero(np.arange(SIZE)[None] < count[:, None])
                for head in range(diff[0] + 1):
                    tail = diff[0] - head
                    fields = []
                    cost = 1.0 + 0.08 * (name != "all") + 0.03 * rev
                    if len(rr):
                        central = self.fit(values[rr, jj], n[rr], labels[rr, head + jj])
                        if central is None:
                            continue
                        cost += central[0]
                        centre = central[1]
                    else:
                        centre = None
                    # Boundary output words may read either length or an
                    # addressed byte from either end of the input.
                    invariants = [
                        ("len", n),
                        ("count", count),
                        ("first", raw[:, 0]),
                        ("last", backwards(raw, n)[:, 0]),
                    ]
                    for j in [*range(head), *range(-tail, 0)]:
                        col = labels[ar, j if j >= 0 else length + j]
                        choices = []
                        for idx, (tag, arg) in enumerate(invariants):
                            f = self.fit(arg, n, col)
                            if f is not None:
                                choices.append((f[0], idx, tag, f[1]))
                        if not choices:
                            break
                        score, _, read, word = min(choices, key=lambda c: c[:2])
                        fields.append((read, word))
                        cost += score
                    if len(fields) != head + tail:
                        continue
                    if best is None or cost < best[0]:
                        best = cost, (name, rev, head, centre, fields)
        return best

    def execute(self, program, x):
        name, rev, head, centre, fields = program
        raw = padded([x])
        n = len(x)
        z, count = next(
            (z, count)
            for tag, z, count in self.views.views(raw, include_degenerate=True)
            if tag == name
        )
        if rev:
            z = backwards(z, count)
        inp = z[0, : count[0]]
        keys = {
            "len": n,
            "count": int(count[0]),
            "first": int(raw[0, 0]),
            "last": int(backwards(raw, np.array([n]))[0, 0]),
        }
        sequence = [(word, keys[read]) for read, word in fields[:head]]
        if len(inp) and centre is None:
            return None
        sequence.extend((centre, int(v)) for v in inp)
        sequence.extend((word, keys[read]) for read, word in fields[head:])
        if len(sequence) > 32:
            return None
        if not sequence:
            return []
        mode = []
        words = []
        starts = []
        args = []
        for (kind, m, w, start), v in sequence:
            mode.append(m)
            words.append(w)
            if kind == "word":
                starts.append(start)
                args.append(v)
            else:
                k = v if kind == "byte" else n * 257 + v
                if k >= len(start) or start[k] < 0:
                    return None
                starts.append(start[k])
                args.append(256)

        def t(v):
            return torch.as_tensor(v, device=self.g.net.initial.device, dtype=torch.long)

        return self.g.net.execute(t(mode), t(starts), t(words)[:, None], t(args)[:, None]).tolist()


@torch.inference_mode()
def run(root, pool, baseline, out, device):
    torch.set_num_threads(2)
    g = models(root, device)
    gen = Adaptive(Emitter(g, root / "expanded-predicates/predicates.pt"))
    out.mkdir(exist_ok=False)
    for d in ("brainfuck", "mlmp"):
        arr = np.load(root / "data" / f"{d}-dev.npy", mmap_mode="r")
        ids = np.load(root / "data" / f"{d}-dev-ids.npy")
        extra = np.load(pool / (d + ".npy"), mmap_mode="r")
        manifest = json.loads((pool / (d + ".json")).read_text())
        mx = {r["task"]: j for j, r in enumerate(manifest)}
        rows = [json.loads(l) for l in (baseline / (d + ".jsonl")).read_text().splitlines()]
        cache = {}
        stat = Counter()
        with (out / (d + ".jsonl")).open("x", buffering=1) as f:
            for r in rows:
                i = r["task"]
                q = r["fold"]
                k = mx[i]
                task = arr[np.flatnonzero(ids == i)[0]]
                x = task[q, 0]
                x = x[x < 256]
                old = r["predicted"]
                pred = old
                detail = None
                # Use adaptive instructions only where a locally consistent
                # program has not already been inferred at this input length.
                if r["route"] not in ("local", "address") and r["local_pairs"] >= 4:
                    if k not in cache:
                        sup = extra[k, : manifest[k]["accepted"]]
                        cache[k] = gen.generate(
                            [v[v < 256] for v in sup[:, 0]],
                            [v[v < 256].tolist() for v in sup[:, 1]],
                        )
                    fit = cache[k]
                    if fit is not None:
                        score, prog = fit
                        if all(
                            gen.execute(prog, a[a < 256]) == b[b < 256].tolist()
                            for j, (a, b) in enumerate(task)
                            if j != q
                        ):
                            value = gen.execute(prog, x)
                            if value is not None:
                                pred = value
                                detail = {"view": prog[0], "cost": score}
                truth = task[q, 1]
                truth = truth[truth < 256].tolist()
                assert truth == r["expected"]
                stat["total"] += 1
                stat["found"] += detail is not None
                stat["correct"] += pred == truth
                stat["won"] += pred == truth and old != truth
                stat["lost"] += pred != truth and old == truth
                f.write(json.dumps(r | {"predicted": pred, "adaptive": detail}) + "\n")
        print(d, dict(stat), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pool", "baseline", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run(a.root, a.pool, a.baseline, a.out, a.device)
