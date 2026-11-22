"""MLMP-style synthesis over a terminating grammar of byte transformations."""

import argparse
import hashlib
import heapq
import itertools
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.brainfuck_nli.data import InputBytes
from experiments.self_play.executor import Brainfuck

# At fragment boundaries the accumulator is under the head; cells to its right
# are zero. The grammar never observes discarded cells to the left.
FRAGMENTS = {
    "sum": ">,[<+>-]<",
    "sub": ">,[<->-]<",
    "twice": "[->++<]>",
    "neg": "[->-<]>",
    "bool": "[[-]>+<]>",
    "read": ",",
    "emit": ".",
    "ifemit": "[.[->+<]]>[<+>-]<",
}
ACTIONS = tuple(FRAGMENTS) + ("shift",)
SHIFT = (-4, -3, -2, -1, 1, 2, 3, 4)
MACHINE = Brainfuck(16384, 1024)


def fragment(op):
    if isinstance(op, int):
        return ("+" if op >= 0 else "-") * abs(op)
    return FRAGMENTS[op]


def source(term):
    return "," + "".join(map(fragment, term)) + "."


def rewrites(term):
    for i, (a, b) in enumerate(itertools.pairwise(term)):
        replacements = []
        if isinstance(a, int) and isinstance(b, int):
            value = (a + b + 128) % 256 - 128
            replacements.append((value,) if value else ())
        if a == b == "neg":
            replacements.append(())
        if a == b == "bool":
            replacements.append(("bool",))
        if b == "read" and (isinstance(a, int) or a in ("twice", "neg", "bool")):
            replacements.append(("read",))
        if isinstance(a, int) and b in ("sum", "sub", "neg", "twice"):
            value = {"neg": -a, "twice": 2 * a}.get(b, a)
            replacements.append((b, value))
        for replacement in replacements:
            yield term[:i] + replacement + term[i + 2 :]


def saturate(term, cap=128):
    """Explore all oriented equalities in all contexts, then extract by source cost."""
    seen, pending = {term}, deque([term])
    while pending and len(seen) < cap:
        for other in rewrites(pending.popleft()):
            if other not in seen:
                seen.add(other)
                pending.append(other)
                if len(seen) == cap:
                    break
    return min(seen, key=lambda t: (len(source(t)), source(t))), bool(pending)


def bounds(term):
    # Each inner transfer loop consumes at most 255 iterations. ifemit and bool
    # each enter their outer loop at most once. Count conservatively by fragment.
    costs = {
        "sum": 1540,
        "sub": 1540,
        "twice": 1540,
        "neg": 1540,
        "bool": 780,
        "ifemit": 3080,
        "emit": 1,
        "read": 1,
    }
    return (
        2 + sum(abs(op) if isinstance(op, int) else costs[op] for op in term),
        1 + sum(op in ("emit", "ifemit") for op in term),
    )


def simulate(term, inputs):
    """Vectorised grammar semantics used only for search and fingerprints."""
    x = inputs[:, 0].copy()
    index = 1
    outputs, masks = [], []
    for op in term:
        if isinstance(op, int):
            x = (x.astype(np.int32) + op).astype(np.uint8)
        elif op in ("sum", "sub", "read"):
            y = inputs[:, index] if index < inputs.shape[1] else np.zeros_like(x)
            index += 1
            x = {"sum": x + y, "sub": x - y, "read": y}[op]
        elif op == "twice":
            x = x + x
        elif op == "neg":
            x = -x
        elif op == "bool":
            x = (x != 0).astype(np.uint8)
        else:
            outputs.append(x)
            masks.append(x != 0 if op == "ifemit" else np.ones_like(x, dtype=bool))
    outputs.append(x)
    masks.append(np.ones_like(x, dtype=bool))
    return [row[mask].tobytes() for row, mask in zip(np.stack(outputs, 1), np.stack(masks, 1))]


def probes(seed):
    rng = np.random.default_rng(seed)
    random = rng.integers(256, size=(16, 16), dtype=np.uint8)
    # Single-coordinate perturbations of the same base establish joint dependence.
    changes = np.tile(random[0], (16, 1))
    changes[np.arange(16), np.arange(16)] ^= 127
    return np.vstack((random, changes, np.zeros_like(random[:1]), np.full_like(random[:1], 255)))


def assess(term, inputs):
    out = simulate(term, inputs)
    varied = len(set(out[:16])) / 16
    if varied < 0.5 or sum(v != out[0] for v in out[16:32]) < 2:
        return None
    if len({len(v) for v in out}) == 1:
        columns = np.array([list(v) for v in out], dtype=np.uint8).T
        if all(np.all(c == c[0]) or (inputs == c[:, None]).all(0).any() for c in columns):
            return None
    digest = hashlib.sha256(b"".join(bytes([len(v)]) + v for v in out)).hexdigest()
    return digest, varied


class SketchPolicy(nn.Module):
    """Policy over the next fragment given previous fragment and sketch position."""

    def __init__(self, depth):
        super().__init__()
        n = len(ACTIONS)
        self.previous = nn.Embedding(n + 1, 32)
        self.position = nn.Embedding(depth, 32)
        self.head = nn.Sequential(nn.Tanh(), nn.Linear(32, n))

    def forward(self, previous, position):
        return self.head(self.previous(previous) + self.position(position))


def fit(policy, opt, trajectories):
    rows = [
        (s[i - 1] if i else len(ACTIONS), i, a, w) for s, w in trajectories for i, a in enumerate(s)
    ]
    prev, pos, action, reward = zip(*rows)
    loss = (
        F.cross_entropy(
            policy(torch.tensor(prev), torch.tensor(pos)), torch.tensor(action), reduction="none"
        )
        * torch.tensor(reward)
    ).mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 1)
    opt.step()


def generate(folder, count, seed, max_attempts, depth=10):
    if count < 2 or depth < 4 or max_attempts < count:
        raise ValueError("Expected count >= 2, depth >= 4 and sufficient attempt budget")
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    policy = SketchPolicy(depth)
    opt = torch.optim.Adam(policy.parameters(), lr=0.003)
    inputs = probes(seed + 1)
    audit_rng = np.random.default_rng(seed + 2)
    accepted, elites, seeds = {}, [], []
    stats = Counter()
    write = lambda name, value: (folder / name).write_text(json.dumps(value, indent=2) + "\n")
    write(
        "request.json",
        {
            "count": count,
            "seed": seed,
            "max_attempts": max_attempts,
            "depth": depth,
            "input_length": 16,
            "output_limit": 32,
            "reference_steps": 16384,
            "tape_length": 1024,
        },
    )
    with (folder / "attempts.jsonl").open("x", buffering=1) as ledger:

        def propose(sketch, phase):
            raw = tuple(
                int(rng.choice(SHIFT)) if ACTIONS[a] == "shift" else ACTIONS[a] for a in sketch
            )
            stats["attempts"] += 1
            steps, length = bounds(raw)
            status = "bound"
            if steps < MACHINE.max_steps and length < 32:
                term, capped = saturate(raw)
                stats["rewrite_cap"] += capped
                code = source(term)
                fp = (
                    assess(term, inputs)
                    if len(code) <= 64 and bounds(term)[0] < MACHINE.max_steps
                    else None
                )
                status = "quality_or_length"
                if fp:
                    key, variability = fp
                    novel = key not in accepted
                    score = variability * (1 if novel else 0.1)
                    entry = (score, float(rng.random()), sketch)
                    if len(elites) < 256:
                        heapq.heappush(elites, entry)
                    else:
                        heapq.heappushpop(elites, entry)
                    status = "duplicate"
                    if novel:
                        # Independent fresh inputs and the actual byte-tape interpreter.
                        audit = audit_rng.integers(256, size=(4, 16), dtype=np.uint8)
                        for x, expected in zip(audit, simulate(raw, audit)):
                            result = MACHINE.execute(code.encode(), InputBytes(x), 32)
                            if (
                                result.output[: result.emitted].tobytes() != expected
                                or result.steps >= 16384
                            ):
                                raise ValueError(f"Compiler/saturation mismatch: {raw!r} => {code}")
                        accepted[key] = {
                            "source": code,
                            "fingerprint": key,
                            "phase": phase,
                            "term": term,
                            "sketch": sketch,
                            "raw": raw,
                        }
                        if phase == "enum":
                            seeds.append(sketch)
                        status = "accepted"
            stats[phase + "_" + status] += 1
            ledger.write(json.dumps([phase, raw, status]) + "\n")

        # Build short sketches in increasing size. Expand integer holes at proposal time.
        for size in range(1, 4):
            for sketch in itertools.product(range(len(ACTIONS)), repeat=size):
                if len(accepted) >= max(1, count // 4) or stats["attempts"] >= max_attempts:
                    break
                propose(sketch, "enum")
        if not seeds:
            raise RuntimeError("Enumeration produced no warm-start examples")
        for _ in range(20):
            fit(policy, opt, [(seeds[i], 1.0) for i in rng.integers(len(seeds), size=32)])
        while len(accepted) < count and stats["attempts"] < max_attempts:
            n = min(64, max_attempts - stats["attempts"])
            sizes = rng.integers(4, depth + 1, size=n)
            prev = torch.full((n,), len(ACTIONS))
            draws = []
            with torch.no_grad():
                for i in range(int(sizes.max())):
                    p = policy(prev, torch.full_like(prev, i)).softmax(-1)
                    prev = torch.multinomial(0.8 * p + 0.2 / len(ACTIONS), 1).squeeze(1)
                    draws.append(prev)
            for row, size in zip(torch.stack(draws, 1).tolist(), sizes):
                propose(tuple(row[:size]), "rl")
                if len(accepted) == count:
                    break
            fit(
                policy,
                opt,
                [(elites[j][2], elites[j][0]) for j in rng.integers(len(elites), size=32)],
            )
            stats["rl_updates"] += 1
    write("stats.json", dict(stats, accepted=len(accepted), complete=len(accepted) == count))
    if len(accepted) != count:
        write("partial.json", list(accepted.values()))
        raise RuntimeError("Exhausted synthesis budget; partial corpus retained")
    records = list(accepted.values())
    rng.shuffle(records)
    val = max(1, count // 8)
    for i, r in enumerate(records):
        r["partition"] = "validation" if i < val else "train"
    write("programs.json", records)
    torch.save(policy.state_dict(), folder / "policy.pt")
    print((folder / "stats.json").read_text(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--max-depth", type=int, default=10)
    a = parser.parse_args()
    generate(
        a.output,
        a.count,
        a.seed,
        a.max_attempts if a.max_attempts is not None else max(2000, 100 * a.count),
        a.max_depth,
    )
