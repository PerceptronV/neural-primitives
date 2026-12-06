"""Counterexample-guided synthesis of recurrent neural list emissions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .conditional import AddressGenerator, backwards, compress, padded
from .layout_search import LayoutGenerator
from .rotation import RINGS, SIZE, Transducer
from .segments import Emitter


class Pieces:
    def __init__(self, emitter):
        self.e = emitter
        self.g = emitter.g
        self.select = AddressGenerator(emitter)

    def bases(self, raw):
        for name, z, n in self.select.views(raw, include_degenerate=True):
            yield name, z, n
        valid = raw < 256
        n = valid.sum(1)
        literal = np.full_like(raw, 256)
        yield "literal", literal, np.ones(len(raw), int)
        length = literal.copy()
        length[:, 0] = n
        yield "length", length, np.ones(len(raw), int)
        ix = np.arange(SIZE)[None]
        for key, rhs in [
            ("size", n[:, None]),
            ("index", ix),
            ("first", raw[:, 0, None]),
            ("last", backwards(raw, n)[:, 0, None]),
        ]:
            for tag, mask in [("lt", raw < rhs), ("eq", raw == rhs), ("gt", raw > rhs)]:
                mask = mask & valid
                yield key + tag, *compress(raw, mask)
                for op, vals in [("keep", raw), ("index", ix), ("size", n[:, None])]:
                    arr = np.where(valid, np.where(mask, vals, 0), 256)
                    yield (key, tag, op), arr, n

    @staticmethod
    def transform(z, n, rev, typ, k):
        if rev:
            z = backwards(z, n)
        j = np.arange(SIZE)[None]
        if typ == "all":
            return z, n
        if typ == "size":
            out = np.full_like(z, 256)
            out[:, 0] = n
            return out, np.ones(len(z), int)
        if typ == "prefix":
            mask = j < k
        elif typ == "skip":
            mask = j >= k
        elif typ == "lastless":
            mask = j < n[:, None] - k
        elif typ == "at":
            mask = j == k
        else:
            raise ValueError(typ)
        return compress(z, (j < n[:, None]) & mask)

    def candidates(self, raw):
        desc = []
        arrays = []
        lens = []
        seen = set()
        base_seen = set()
        for name, z, n in self.bases(raw):
            z = z.astype(np.int16)
            n = n.astype(np.int16)
            k0 = z.tobytes() + n.tobytes()
            if k0 in base_seen:
                continue
            base_seen.add(k0)
            for rev in (False, True):
                ops = [("all", 0), ("size", 0)]
                for k in range(1, 10):
                    ops.extend((t, k) for t in ("prefix", "skip", "lastless", "at"))
                for typ, k in ops:
                    v, l = self.transform(z, n, rev, typ, k)
                    if not l.any():
                        continue
                    key = v.tobytes() + l.astype(np.int16).tobytes()
                    if key in seen:
                        continue
                    seen.add(key)
                    desc.append((name, rev, typ, k))
                    arrays.append(v)
                    lens.append(l)
        a = np.stack(arrays)
        l = np.stack(lens)
        # Preselect events spread across all support rows for fast rejection.
        mask = np.arange(SIZE)[None, None, :] < l[:, :, None]
        sums = mask.reshape(len(l), -1).cumsum(1)
        targets = np.rint((sums[:, -1, None] - 1) * np.linspace(0, 1, 6)).astype(int) + 1
        loc = np.stack([(sums >= q[:, None]).argmax(1) for q in targets.T], 1)
        return desc, a, l, loc // SIZE, loc % SIZE

    def propose(self, raw, ys):
        lengths = np.array([len(y) for y in ys])
        S = len(ys)
        if not lengths.any():
            return []
        labels = np.zeros((S, 33), int)
        for j, y in enumerate(ys):
            labels[j, : len(y)] = y
        desc, args, d, rows, points = self.candidates(raw)
        items = np.arange(len(d))[:, None]
        probe = args[items, rows, points]
        frontier = [(0.0, np.zeros(S, int), [])]
        seen = {}
        for step in range(12):
            nexts = {}
            best = None
            for cost, offset, path in frontier:
                upto = offset + d
                eligible = np.flatnonzero((upto <= lengths).all(1))
                if not len(eligible):
                    continue
                er = rows[eligible]
                targets = labels[er, offset[er] + points[eligible]]
                for mode, ring in enumerate(RINGS):
                    inv = self.e.inverse[mode]
                    ok = np.flatnonzero((targets < ring).all(1))
                    idx = eligible[ok]
                    if not len(idx):
                        continue
                    initials = inv[probe[idx], targets[ok]]
                    hit = (initials == initials[:, :1]).all(1)
                    for v in np.flatnonzero(hit.any(1)):
                        i = idx[v]
                        new = upto[i]
                        key = new.tobytes()
                        name, rev, typ, k = desc[i]
                        price = (
                            1
                            + (0.15 if name != "all" else 0)
                            + 0.07 * rev
                            + 0.04 * (typ != "all")
                            + 0.002 * k
                        )
                        if seen.get(key, 1e10) <= cost + price:
                            continue
                        mask = np.arange(SIZE)[None] < d[i, :, None]
                        rr, jj = np.nonzero(mask)
                        yy = labels[rr, offset[rr] + jj]
                        if yy.max() >= ring:
                            continue
                        words = np.flatnonzero(hit[v])
                        start = initials[v, 0, words]
                        check = inv[args[i, rr, jj, None], yy[:, None], words]
                        keep = np.flatnonzero((check == start).all(0))
                        if not len(keep):
                            continue
                        pick = keep[(self.e.bias[mode, start[keep]] - 0.03 * words[keep]).argmax()]
                        cmd = (desc[i], mode, int(words[pick]), int(start[pick]))
                        item = (cost + price, new, path + [cmd])
                        seen[key] = item[0]
                        if np.array_equal(new, lengths):
                            if best is None or item[0] < best[0]:
                                best = item
                        else:
                            nexts[key] = item
            if best is not None:
                return best[2]
            if not nexts:
                return None
            frontier = sorted(nexts.values(), key=lambda v: v[0] + 0.42 * (lengths - v[1]).mean())[
                :8
            ]
        return None

    def execute(self, prog, raw, neural):
        needed = {cmd[0][0] for cmd in prog}
        banks = {name: (z, n) for name, z, n in self.bases(raw) if name in needed}
        out = [[] for x in raw]
        for (name, rev, typ, k), m, w, start in prog:
            z, n = self.transform(*banks[name], rev, typ, k)
            rr, jj = np.nonzero(np.arange(SIZE)[None] < n[:, None])
            if not len(rr):
                continue
            args = z[rr, jj]
            if neural:
                device = self.g.net.initial.device
                t = torch.as_tensor(args, device=device)
                p = torch.ones_like(t)
                emitted = self.g.net.execute(
                    p * m, p * start, (p * w)[:, None], t[:, None]
                ).tolist()
            else:
                emitted = self.g.decode[
                    m, self.g.bins(self.g.startphase[m, start] + self.g.phase[m, w, args])
                ]
            for i, v in zip(rr, emitted):
                out[i].append(int(v))
        return out

    def infer(self, xs, ys, query):
        raw = padded(xs)
        length = np.array([len(y) for y in ys])
        n = (raw < 256).sum(1)
        # Include extremes, intermediate lengths, and deterministic random
        # support cases. The query label is never available to the generator.
        ix = np.argsort(length * 19 + n, kind="stable")
        chosen = list(
            dict.fromkeys(ix[np.linspace(0, len(ix) - 1, min(8, len(ix)), dtype=int)].tolist())
        )
        expected = [list(y) for y in ys]
        for _ in range(4):
            program = self.propose(raw[chosen], [ys[i] for i in chosen])
            if program is None:
                return None, None
            outcomes = self.execute(program, raw, False)
            wrong = [i for i, (a, b) in enumerate(zip(outcomes, expected)) if a != b]
            if not wrong:
                return self.execute(program, padded([query]), True)[0], program
            missed = [i for i in wrong if i not in chosen]
            if not missed:
                return None, None
            chosen.extend(
                missed[j]
                for j in np.unique(np.linspace(0, len(missed) - 1, min(3, len(missed)), dtype=int))
            )
        return None, None


@torch.inference_mode()
def run(root, pool, baseline, out, device):
    torch.set_num_threads(2)
    ck = torch.load(root / "expanded-rotation/model.pt", map_location=device, weights_only=True)
    net = Transducer(ck["vocab"]).to(device).eval()
    net.load_state_dict(ck["weights"])
    g = LayoutGenerator(net, ck["zeros"], root / "expanded-layouts/layouts.npz")
    gen = Pieces(Emitter(g, root / "expanded-predicates/predicates.pt"))
    out.mkdir(exist_ok=False)
    for d in ("brainfuck", "mlmp"):
        a = np.load(root / "data" / f"{d}-dev.npy", mmap_mode="r")
        ids = np.load(root / "data" / f"{d}-dev-ids.npy")
        manifest = json.loads((pool / (d + ".json")).read_text())
        extra = np.load(pool / (d + ".npy"), mmap_mode="r")
        mx = {r["task"]: k for k, r in enumerate(manifest)}
        rows = [json.loads(s) for s in (baseline / (d + ".jsonl")).read_text().splitlines()]
        stats = Counter()
        cached = {}
        with (out / (d + ".jsonl")).open("x", buffering=1) as f:
            for r in rows:
                task = a[np.flatnonzero(ids == r["task"])[0]]
                q = r["fold"]
                k = mx[r["task"]]
                x = task[q, 0]
                x = x[x < 256]
                old = r["predicted"]
                pred = old
                prog = None
                # A global emission program must generalise from the extra
                # support bank to all three labelled examples in the quartet.
                # Using extras first means the proposed program is reusable.
                if r["route"] != "local":
                    if k not in cached:
                        sup = extra[k, : manifest[k]["accepted"]]
                        xx = [s[s < 256] for s in sup[:, 0]]
                        yy = [s[s < 256].tolist() for s in sup[:, 1]]
                        _, cached[k] = gen.infer(xx, yy, xx[0])
                    prog = cached[k]
                    if prog is not None:
                        sx = [s[s < 256] for j, s in enumerate(task[:, 0]) if j != q]
                        sy = [s[s < 256].tolist() for j, s in enumerate(task[:, 1]) if j != q]
                        if gen.execute(prog, padded(sx), False) != sy:
                            prog = None
                    if prog is not None:
                        pred = gen.execute(prog, padded([x]), True)[0]
                truth = task[q, 1]
                truth = truth[truth < 256].tolist()
                assert truth == r["expected"]
                stats["total"] += 1
                stats["correct"] += pred == truth
                stats["found"] += prog is not None
                stats["won"] += pred == truth and old != truth
                stats["lost"] += pred != truth and old == truth
                f.write(json.dumps(r | {"predicted": pred, "pieces": prog}) + "\n")
        print(d, dict(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pool", "baseline", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run(a.root, a.pool, a.baseline, a.out, a.device)
