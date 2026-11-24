"""Generate neural byte programs with data-dependent list addresses.

A view supplies one ordered selection of input bytes. Layout branches can
depend on source and selected lengths. Each emitted byte is still an opaque
instruction and initial-state token for the pooled neural interpreter.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .layout_search import LayoutGenerator
from .rotation import RINGS, SIZE, Transducer
from .segments import Emitter


def padded(rows):
    out = np.full((len(rows), SIZE), 256, np.int64)
    for i, x in enumerate(rows):
        out[i, : len(x)] = x
    return out


def compress(raw, valid):
    width = raw.shape[1]
    order = np.argsort(~valid, axis=1, kind="stable")
    result = np.take_along_axis(raw, order, axis=1)
    count = valid.sum(1)
    result[np.arange(width)[None] >= count[:, None]] = 256
    return result, count


def backwards(raw, n):
    ix = n[:, None] - 1 - np.arange(raw.shape[1])
    return np.where(ix >= 0, np.take_along_axis(raw, ix.clip(0), axis=1), 256)


class AddressGenerator:
    def __init__(self, emitter):
        self.emitter = emitter
        self.g = emitter.g
        self.net = self.g.net

    def views(self, raw, include_degenerate=False):
        valid = raw < 256
        n = valid.sum(1)
        index = np.arange(SIZE)[None]
        yield "all", raw, n
        # Byte bit and order tests are shared addressing operations over
        # both alphabets; all arithmetic emission words are learned.
        masks = [("mask" + str(i), v[raw]) for i, v in enumerate(self.emitter.val)]
        masks.extend(("bit" + str(i), (raw & (1 << i)) != 0) for i in range(8))
        for name, selected in masks:
            mask = selected & valid
            for tag, b in (("", mask), ("not-", valid & ~mask)):
                if not include_degenerate and (not b.any() or np.array_equal(b, valid)):
                    continue
                yield tag + name, *compress(raw, b)
            k = mask.sum(1)[:, None]
            for tag, b in [("skip-count", index >= k), ("prefix-count", index < k)]:
                yield tag + name, *compress(raw, b & valid)
        for name, k in [
            ("first", raw[:, 0]),
            ("last", backwards(raw, n)[:, 0]),
            ("min", raw.min(1)),
            ("max", np.where(valid, raw, 0).max(1)),
        ]:
            for tag, b in [
                ("prefix", index < k[:, None]),
                ("skip", index >= k[:, None]),
                ("suffix", index >= n[:, None] - k[:, None]),
            ]:
                yield tag + name, *compress(raw, b & valid)

    def field(self, args, y):
        if np.all(y == y[0]):
            m = int(y[0] >= 100)
            return m, int(self.g.id_for_raw[m, y[0]]), 0, int(self.g.zeros[m]), True
        probes = np.unique(np.linspace(0, len(y) - 1, min(8, len(y)), dtype=int))
        for m, ring in enumerate(RINGS):
            if max(y) >= ring:
                continue
            inverse = self.emitter.inverse[m]
            start = inverse[args[0], y[0]]
            equal = (inverse[args[probes], y[probes, None]] == start).all(0)
            for addr, w in zip(*np.nonzero(equal)):
                sid = start[addr, w]
                if (inverse[args[:, addr], y, w] == sid).all():
                    return m, int(sid), int(addr), int(w), False
        return None

    def execute(self, code, row):
        if not code:
            return []
        mode, initial, addr, word, literal = map(np.array, zip(*code))
        args = np.where(literal, 256, row[addr])

        def tensor(v):
            return torch.as_tensor(v, device=self.net.initial.device)

        return self.net.execute(
            tensor(mode), tensor(initial), tensor(word[:, None]), tensor(args[:, None])
        ).tolist()

    def generate(self, xs, ys, query):
        raw = padded([*xs, query])
        n = (raw < 256).sum(1)
        rev = backwards(raw, n)
        length = np.array([len(y) for y in ys])
        labels = np.full((len(ys), 32), -1, int)
        for j, y in enumerate(ys):
            labels[j, : len(y)] = y
        distinct = set()
        best = None
        for view, z, count in self.views(raw):
            # Deduplicate using supports only. Equal support views retain the
            # simpler first representation in the fixed enumeration.
            signature = (z[:-1].tobytes(), count[:-1].tobytes())
            if signature in distinct:
                continue
            distinct.add(signature)
            back = backwards(z, count)
            arguments = np.column_stack((z, back, raw, rev, n, count))
            groups = [("view", count), ("joint", count * 17 + n), ("raw", n)]
            for branch, key in groups:
                keep = np.flatnonzero(key[:-1] == key[-1])
                if len(keep) < 8:
                    continue
                size = length[keep[0]]
                if not (length[keep] == size).all():
                    continue
                # Larger homogeneous samples supply stronger evidence. Among
                # equal samples prefer a shorter solution, then earlier views.
                if best is not None and len(keep) < best[0][0]:
                    continue
                code = []
                for j in range(size):
                    word = self.field(arguments[keep], labels[keep, j])
                    if word is None:
                        break
                    code.append(word)
                if len(code) != size:
                    continue
                cost = sum(
                    (not literal) * (1 + (addr >= 2 * SIZE)) for _, _, addr, _, literal in code
                )
                rank = (len(keep), -cost, -int(branch == "joint"))
                if best is None or rank > best[0]:
                    best = (rank, code, arguments[-1], view, branch)
        if best is None:
            return None, None
        rank, code, row, view, branch = best
        return self.execute(code, row), {"view": view, "branch": branch, "fit": rank[0]}


@torch.inference_mode()
def run(root, base, out, device, budget):
    torch.set_num_threads(2)
    ck = torch.load(root / "expanded-rotation/model.pt", map_location=device, weights_only=True)
    net = Transducer(ck["vocab"]).to(device).eval()
    net.load_state_dict(ck["weights"])
    g = LayoutGenerator(net, ck["zeros"], root / "expanded-layouts/layouts.npz")
    gen = AddressGenerator(Emitter(g, root / "expanded-predicates/predicates.pt"))
    out.mkdir(exist_ok=False)
    for d in ("brainfuck", "mlmp"):
        records = [json.loads(l) for l in (base / (d + ".jsonl")).read_text().splitlines()]
        pool = root / "fixed-query-pool-1024"
        manifest = json.loads((pool / (d + ".json")).read_text())
        ix = {r["task"]: j for j, r in enumerate(manifest)}
        extra = np.load(pool / (d + ".npy"), mmap_mode="r")
        ids = np.load(root / "data" / f"{d}-dev-ids.npy")
        arr = np.load(root / "data" / f"{d}-dev.npy", mmap_mode="r")
        stats = Counter()
        with (out / (d + ".jsonl")).open("x", buffering=1) as f:
            for r in records:
                i = r["task"]
                q = r["fold"]
                k = ix[i]
                task = arr[np.flatnonzero(ids == i)[0]]
                sup = np.concatenate(
                    (
                        np.delete(task, q, axis=0),
                        extra[k, : min(manifest[k]["accepted"], budget - 3)],
                    )
                )
                assert len(sup) == r["supports"]
                pred = None
                detail = None
                if r["route"] != "local":
                    xs = [x[x < 256] for x in sup[:, 0]]
                    ys = [y[y < 256] for y in sup[:, 1]]
                    x = task[q, 0]
                    pred, detail = gen.generate(xs, ys, x[x < 256])
                old = r["predicted"]
                truth = task[q, 1]
                truth = truth[truth < 256].tolist()
                assert truth == r["expected"]
                if detail is None:
                    pred = old
                stats["total"] += 1
                stats["found"] += detail is not None
                stats["correct"] += pred == truth
                stats["gained"] += pred == truth and old != truth
                stats["lost"] += pred != truth and old == truth
                f.write(json.dumps(r | {"predicted": pred, "address_program": detail}) + "\n")
        print(d, dict(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--supports", type=int, default=1027)
    a = p.parse_args()
    run(a.root, a.baseline, a.output, a.device, a.supports)
