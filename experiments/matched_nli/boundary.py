"""Extrapolate neural addressing programs across neighbouring input lengths."""

import argparse
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from .missing_length import models
from .rotation import RINGS


def extrapolate(series, distance, modulus=None):
    """Infer an integer finite-difference sequence with two held-back checks."""
    v = np.array(series, dtype=np.int64)
    if modulus is not None:
        v = v % modulus
    levels = [v]
    for degree in range(4):
        cur = levels[-1]
        if len(cur) < 3:
            break
        if (cur == cur[0]).all():
            first = [x[0].copy() for x in levels]
            for _ in range(distance):
                for j in reversed(range(degree)):
                    first[j] = first[j] - first[j + 1]
                    if modulus is not None:
                        first[j] %= modulus
            return first[0], degree
        nxt = np.diff(cur, axis=0)
        levels.append(nxt if modulus is None else nxt % modulus)
    return None


class Boundary:
    def __init__(self, g):
        self.g = g
        self.nonconstant = []
        for m, ring in enumerate(RINGS):
            phases = g.phase[m, :, : min(ring + 1, 256)]
            values = np.rint(phases * ring).astype(int) % ring
            self.nonconstant.append((values != values[:, :1]).any(1))

    def project(self, raw, profile, i, length, q, side):
        lens, mode, cmd = profile
        m = int(mode[i, length])
        size = int(lens[i, length])
        if size < 0:
            return None
        result = []
        for addr, word, start in cmd[i, length, :size]:
            addr, word, start = map(int, (addr, word, start))
            initial = int(raw[m, start])
            if self.nonconstant[m][word]:
                addr = addr if side == 0 else q - length + addr
                if not 0 <= addr < q:
                    continue
            else:
                addr = 0
                word = self.g.zeros[m]
            result.append((m, addr, word, initial))
        groups = []
        for token, sequence in groupby(result):
            groups.append((token, sum(1 for _ in sequence)))
        return groups

    def generate(self, profile, i, q):
        lens = profile[0][i]
        best = None
        for direction in (-1, 1):
            ns = []
            for n in range(q + direction, 17 if direction == 1 else -1, direction):
                if lens[n] < 0:
                    break
                ns.append(n)
            for side in (0, 1):
                rows = [self.project(self.g.raw_starts, profile, i, n, q, side) for n in ns]
                for count in range(3, len(rows) + 1):
                    data = rows[:count]
                    if any(len(v) != len(data[0]) for v in data):
                        break
                    code = []
                    degree = 0
                    for column in zip(*data):
                        tokens, repetitions = zip(*column)
                        modes, addrs, words, values = zip(*tokens)
                        # A source word may be represented by either register.
                        # Cross-register literal identity is canonical.
                        literals = all(w == self.g.zeros[m] for m, w in zip(modes, words))
                        if literals:
                            m = int(max(values) >= 100)
                            addr = 0
                            w = self.g.zeros[m]
                        else:
                            if len(set(zip(modes, addrs, words))) != 1:
                                break
                            m, addr, w = modes[0], addrs[0], words[0]
                        nrep = extrapolate(repetitions, 1)
                        value = extrapolate(values, 1, RINGS[m])
                        if value is None or nrep is None:
                            break
                        copies = int(nrep[0])
                        v = int(value[0])
                        if copies < 0 or copies + len(code) > 32:
                            break
                        degree += value[1] + nrep[1]
                        code.extend([(m, addr, w, int(self.g.id_for_raw[m, v]), literals)] * copies)
                    else:
                        rank = (count, -degree, -side)
                        if best is None or rank > best[0]:
                            best = (rank, code)
        return best

    def execute(self, code, x):
        if not code:
            return []
        modes, addr, w, initial, literal = map(np.array, zip(*code))
        arg = np.full(len(code), 256)
        if (~literal).any():
            arg[~literal] = x[addr[~literal]]

        def to(v):
            return torch.as_tensor(v, device=self.g.net.initial.device)

        return self.g.net.execute(to(modes), to(initial), to(w[:, None]), to(arg[:, None])).tolist()


@torch.inference_mode()
def evaluate(root, profile, baseline, out, device):
    torch.set_num_threads(2)
    gen = Boundary(models(root, device))
    fold = profile / "profiles"
    f = np.load(fold / "layouts.npz")
    data = [f["length"], f["mode"], f["commands"]]
    ids = {
        (d, int(i)): j
        for j, (d, i) in enumerate(json.loads((fold / "membership.json").read_text()))
    }
    out.mkdir(exist_ok=False)
    for d in ("brainfuck", "mlmp"):
        indices = np.load(root / "data" / f"{d}-dev-ids.npy")
        arr = np.load(root / "data" / f"{d}-dev.npy", mmap_mode="r")
        rows = [json.loads(l) for l in (baseline / (d + ".jsonl")).read_text().splitlines()]
        stat = Counter()
        with (out / (d + ".jsonl")).open("x", buffering=1) as dest:
            for r in rows:
                i = r["task"]
                q = r["fold"]
                k = ids[d, i * 4 + q]
                item = arr[np.flatnonzero(indices == i)[0], q]
                x = item[0][item[0] < 256]
                n = len(x)
                old = r["predicted"]
                pred = old
                detail = None
                if data[0][k, n] < 0:
                    proposal = gen.generate(data, k, n)
                    if proposal is not None:
                        rank, code = proposal
                        pred = gen.execute(code, x)
                        detail = {
                            "consecutive_lengths": rank[0],
                            "degree_sum": -rank[1],
                            "code": code,
                        }
                y = item[1][item[1] < 256].tolist()
                assert y == r["expected"]
                stat["found"] += detail is not None
                stat["total"] += 1
                stat["correct"] += pred == y
                stat["won"] += pred == y and old != y
                stat["lost"] += pred != y and old == y
                dest.write(json.dumps(r | {"predicted": pred, "length_transfer": detail}) + "\n")
        print(d, dict(stat), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "profile", "baseline", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    evaluate(a.root, a.profile, a.baseline, a.output, a.device)
