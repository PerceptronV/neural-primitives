"""Induce length-indexed neural instruction sequences from extra native supports."""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .layout_search import LayoutGenerator
from .rotation import RINGS, Transducer
from .rotation_search import Search
from .segments import Emitter


def solve_power(matrix, targets, prime, modulus):
    """Solve an overdetermined modular system when unit pivots span its columns."""
    a = np.column_stack((matrix, targets)).astype(np.int64) % modulus
    rank = matrix.shape[1]
    if len(a) < rank:
        return None
    for j in range(rank):
        candidates = np.flatnonzero(a[j:, j] % prime)
        if not len(candidates):
            return None
        k = j + candidates[0]
        a[[j, k]] = a[[k, j]]
        pivot = a[j] * pow(int(a[j, j]), -1, modulus) % modulus
        a = (a - a[:, j, None] * pivot) % modulus
        a[j] = pivot
    if a[rank:, rank:].any():
        return None
    return a[:rank, rank:]


def coefficients(matrix, targets, ring):
    if ring == 256:
        return solve_power(matrix, targets, 2, 256)
    a = solve_power(matrix, targets, 2, 4)
    b = solve_power(matrix, targets, 5, 25)
    if a is None or b is None:
        return None
    return (25 * a + 76 * b) % 100


class LocalGenerator:
    def __init__(self, emitter):
        self.emitter = emitter
        self.layout = emitter.g
        self.encoding = []
        for m, ring in enumerate(RINGS):
            args = np.arange(min(256, ring + 1))
            slopes = {}
            for word, phase in enumerate(self.layout.phase[m]):
                effects = np.rint(phase[args] * ring).astype(int) % ring
                if np.array_equal(effects, (effects[1] * args) % ring):
                    slopes.setdefault(int(effects[1]), word)
            # Encode a coefficient by the shortest string of learned words
            # reproducing it over the register alphabet.
            paths = {0: ()}
            queue = deque(paths)
            while queue:
                v = queue.popleft()
                for shift, word in slopes.items():
                    nxt = (v + shift) % ring
                    if nxt not in paths:
                        paths[nxt] = (*paths[v], word)
                        queue.append(nxt)
            self.encoding.append(paths)

    def generate(self, xs, ys):
        if len(xs) < 4 or len({len(y) for y in ys}) != 1:
            return None
        a = np.stack(xs)
        b = np.asarray(ys, dtype=int)
        if not b.shape[1]:
            return []
        out = []
        for field in b.T:
            candidates = []
            for mode, ring in enumerate(RINGS):
                if field.max() >= ring:
                    continue
                if (field == field[0]).all():
                    candidates.append((0, mode, int(self.layout.id_for_raw[mode, field[0]]), ()))
                for address, col in enumerate(a.T):
                    starts = self.emitter.inverse[mode][col, field]
                    for word in np.flatnonzero((starts == starts[0]).all(0)):
                        candidates.append((1, mode, int(starts[0, word]), ((address, int(word)),)))
                matrix = np.column_stack((np.ones(len(a), int), a))
                params = coefficients(matrix, field, ring)
                if params is None:
                    continue
                co = params[:, 0]
                if any(v not in self.encoding[mode] for v in co[1:]):
                    continue
                body = tuple(
                    (j, word) for j, v in enumerate(co[1:]) for word in self.encoding[mode][v]
                )
                candidates.append((len(body), mode, int(self.layout.id_for_raw[mode, co[0]]), body))
            if not candidates:
                return None
            _, mode, initial, body = min(candidates)
            out.append((mode, initial, body))
        return out

    def execute(self, program, x):
        if not program:
            return []
        modes, initial, bodies = zip(*program)
        width = max(1, max(map(len, bodies)))
        words = np.array([[self.layout.zeros[m]] * width for m in modes])
        args = np.full_like(words, 256)
        for j, body in enumerate(bodies):
            for k, (addr, word) in enumerate(body):
                words[j, k] = word
                args[j, k] = x[addr]

        def tensor(v):
            return torch.as_tensor(v, device=self.layout.net.initial.device)

        return self.layout.net.execute(
            tensor(modes), tensor(initial), tensor(words), tensor(args)
        ).tolist()


@torch.inference_mode()
def run(root, out, budget, device, programs, pool=None, allow_short=False, conditional=False):
    torch.set_num_threads(2)
    ck = torch.load(root / "expanded-rotation/model.pt", map_location=device, weights_only=True)
    net = Transducer(ck["vocab"]).to(device).eval()
    net.load_state_dict(ck["weights"])
    layout = LayoutGenerator(net, ck["zeros"], root / "expanded-layouts/layouts.npz")
    emitter = Emitter(layout, root / "expanded-predicates/predicates.pt")
    local = LocalGenerator(emitter)
    if conditional:
        from .conditional import AddressGenerator

        addressing = AddressGenerator(emitter)
    dense = Search(net, ck["zeros"], 32768)
    out.mkdir(exist_ok=False)
    pool = pool or root / "fixed-query-pool"
    for domain in ("brainfuck", "mlmp"):
        manifest = json.loads((pool / (domain + ".json")).read_text())
        extras = np.load(pool / (domain + ".npy"), mmap_mode="r")
        data = root / "data"
        ids = np.load(data / f"{domain}-dev-ids.npy")
        arr = np.load(data / f"{domain}-dev.npy", mmap_mode="r")
        total = correct = 0
        with (out / (domain + ".jsonl")).open("x", buffering=1) as f:
            for index, rec in enumerate(manifest[:programs]):
                task = arr[np.flatnonzero(ids == rec["task"])[0]]
                if rec["accepted"] < budget - 3 and not allow_short:
                    raise ValueError("Insufficient distinct extra supports")
                extra = extras[index, : min(rec["accepted"], budget - 3)]
                for q in range(4):
                    support = np.concatenate((np.delete(task, q, axis=0), extra))
                    xs = [v[v < 256].astype(np.int64) for v in support[:, 0]]
                    ys = [v[v < 256].tolist() for v in support[:, 1]]
                    x = task[q, 0]
                    x = x[x < 256].astype(np.int64)
                    same = [j for j, v in enumerate(xs) if len(v) == len(x)]
                    # Entry selection depends only on query length. Entries can
                    # equivalently be inferred for every length in advance.
                    code = local.generate([xs[j] for j in same], [ys[j] for j in same])
                    detail = None
                    if code is None and conditional:
                        pred, detail = addressing.generate(xs, ys, x)
                    if detail is not None:
                        route = "address"
                    elif code is not None:
                        pred = local.execute(code, x)
                        route = "local"
                    else:
                        code = emitter.generate(xs[:99], ys[:99])
                        if code is not None:
                            pred = emitter.execute(code, x)
                            route = "emission"
                        else:
                            fit = layout.generate(xs[:11], ys[:11])
                            pred = layout.execute(fit, x) if fit.support_errors == 0 else None
                            route = "layout"
                            if pred is None:
                                pred = dense.execute(dense.generate(xs[:11], ys[:11]), x)
                                route = "dense"
                    truth = task[q, 1]
                    truth = truth[truth < 256].tolist()
                    total += 1
                    correct += pred == truth
                    f.write(
                        json.dumps(
                            {
                                "task": rec["task"],
                                "fold": q,
                                "supports": len(xs),
                                "local_pairs": len(same),
                                "route": route,
                                "address_program": detail,
                                "predicted": pred,
                                "expected": truth,
                            }
                        )
                        + "\n"
                    )
        print(domain, correct, total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--supports", type=int, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--programs", type=int, default=128)
    p.add_argument("--pool", type=Path)
    p.add_argument(
        "--allow-short",
        action="store_true",
        help="Use every available support on an exhausted draw and record its actual count.",
    )
    p.add_argument("--conditional", action="store_true")
    a = p.parse_args()
    run(a.root, a.out, a.supports, a.device, a.programs, a.pool, a.allow_short, a.conditional)
