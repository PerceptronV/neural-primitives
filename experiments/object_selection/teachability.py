"""Frozen-language diagnostics; factor metadata is confined to evaluation/edit fitting."""

from collections import Counter, defaultdict
from itertools import combinations, product

import numpy as np
import torch
from torch.nn import functional as F

from language_regularisation.common.interfaces import Program


def image_lookup(manifest):
    lookup = defaultdict(list)
    for i, row in enumerate(manifest["images"]):
        split, role = row["id"].split("/")[:2]
        lookup[(split, role, tuple(row["category"]))].append(i)
    return dict(lookup)


def is_ood(category):
    return all(v >= 2 for v in category)


def make_board(source, target, cats, rng, *, selective=False):
    """Both endpoints and five distinct distractors, in a random fixed order."""
    chosen = [source, target]
    if selective:
        for f in range(3):
            opts = [
                c
                for c in cats
                if c not in chosen
                and sum(a != b for a, b in zip(c, target)) == 1
                and c[f] != target[f]
            ]
            if opts:
                chosen.append(opts[int(rng.integers(len(opts)))])
    rest = [c for c in cats if c not in chosen]
    chosen += [rest[i] for i in rng.choice(len(rest), 7 - len(chosen), replace=False)]
    return [chosen[i] for i in rng.permutation(7)]


def build_evaluations(manifest, seed):
    lookup = image_lookup(manifest)
    cats = sorted({tuple(r["category"]) for r in manifest["images"]})
    if cats != list(product(range(4), repeat=3)):
        raise ValueError("Requires the original 64-category ontology")
    rng = np.random.default_rng(seed)
    pairs = []
    for board_id, (a, b) in enumerate(combinations(cats, 2)):
        split = "test_ood" if is_ood(a) or is_ood(b) else "val_id"
        pool = cats if split == "test_ood" else [c for c in cats if not is_ood(c)]
        board = make_board(a, b, pool, rng)
        indices = [int(rng.choice(lookup[split, "candidate", c])) for c in board]
        group = (
            "ood_ood" if is_ood(a) and is_ood(b) else ("mixed" if split == "test_ood" else "id_id")
        )
        for cat in (a, b):
            goals = lookup[split, "goal", cat]
            if len(goals) != 8:
                raise ValueError("Expected exactly eight evaluation goal views")
            for goal in goals:
                pairs.append(
                    {
                        "id": f"bidirectional/{board_id}/{goal}",
                        "board": board_id,
                        "candidates": indices,
                        "goal": goal,
                        "target": board.index(cat),
                        "factors": cat,
                        "task": str(cat),
                        "group": group,
                    }
                )
    edits = []
    for f in range(3):
        other = [j for j in range(3) if j != f]
        for a, b in product(range(4), repeat=2):
            if a == b:
                continue
            rule = f"{f}:{a}:{b}"
            for context in product(range(4), repeat=2):
                if sum(context) % 2 == 0:
                    continue
                source = [0] * 3
                source[f] = a
                for j, v in zip(other, context):
                    source[j] = v
                target = source.copy()
                target[f] = b
                source, target = tuple(source), tuple(target)
                split = "test_ood" if is_ood(source) or is_ood(target) else "val_id"
                pool = cats if split == "test_ood" else [c for c in cats if not is_ood(c)]
                board = make_board(source, target, pool, rng, selective=True)
                indices = [int(rng.choice(lookup[split, "candidate", c])) for c in board]
                for view, (goal, target_goal) in enumerate(
                    zip(lookup[split, "goal", source], lookup[split, "goal", target])
                ):
                    edits.append(
                        {
                            "id": f"edit/{rule}/{context}/{view}",
                            "rule": rule,
                            "factor": f,
                            "context": context,
                            "source": source,
                            "factors": target,
                            "goal": goal,
                            "target_goal": target_goal,
                            "candidates": indices,
                            "target": board.index(target),
                            "group": "ood_touch" if split == "test_ood" else "id",
                        }
                    )
    validate_pairs(pairs)
    return pairs, edits


def validate_pairs(rows):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate trial identity")
    boards = defaultdict(list)
    for r in rows:
        boards[tuple(r["candidates"])].append(r)
    seen = set()
    for board, group in boards.items():
        counts = Counter(tuple(r["factors"]) for r in group)
        if (
            len(board) != 7
            or len(set(board)) != 7
            or len(counts) != 2
            or set(counts.values()) != {8}
        ):
            raise ValueError("Every exact board must test both endpoints with eight views")
        seen.add(tuple(sorted(counts)))
    if len(seen) != 2016 or len(rows) != 32256:
        raise ValueError("Missing category pair or direction")


def collision_report(rows, codes):
    groups = defaultdict(Counter)
    for r in rows:
        code = tuple(map(int, codes[r["goal"]]))
        groups[tuple(r["candidates"]), code][int(r["target"])] += 1
    conflicts = [
        {
            "board": list(board),
            "code": list(code),
            "targets": {str(k): v for k, v in counts.items()},
        }
        for (board, code), counts in groups.items()
        if len(counts) > 1
    ]
    errors = sum(sum(c.values()) - max(c.values()) for c in groups.values())
    return {
        "records": len(rows),
        "unavoidable_errors": errors,
        "ceiling": 1 - errors / len(rows),
        "conflict_groups": len(conflicts),
        "witnesses": conflicts,
        "unique_codes": len({tuple(codes[r["goal"]]) for r in rows}),
    }


def rewrite(codes, rule):
    rule = np.asarray(rule)
    return np.where(rule[None, :] >= 0, rule[None, :], np.asarray(codes))


def fit_edits(manifest, codes, seed):
    lookup = image_lookup(manifest)
    candidates = sorted(product(range(-1, 4), repeat=4), key=lambda r: (sum(v >= 0 for v in r), r))
    candidates = np.asarray(candidates, dtype=np.int64)
    result = {}
    rng = np.random.default_rng(seed)
    for f in range(3):
        other = [j for j in range(3) if j != f]
        for a, b in product(range(4), repeat=2):
            if a == b:
                continue
            contexts, scores = [], np.zeros(len(candidates), dtype=np.float64)
            for context in product(range(4), repeat=2):
                if sum(context) % 2:
                    continue
                source = [0] * 3
                source[f] = a
                for j, v in zip(other, context):
                    source[j] = v
                target = source.copy()
                target[f] = b
                source, target = tuple(source), tuple(target)
                if is_ood(source) or is_ood(target):
                    continue
                si, ti = lookup["train_fit", "goal", source], lookup["train_fit", "goal", target]
                s, t = codes[si], codes[ti]
                if min(s.min(), t.min()) < 0:
                    raise ValueError("Missing calibration codes")
                proposed = np.where(candidates[:, None, :] >= 0, candidates[:, None, :], s[None])
                # All source/target views, not a potentially spurious view pairing.
                scores += (proposed[:, :, None, :] == t[None, None]).all(-1).mean((1, 2))
                contexts.append(list(context))
            scores /= len(contexts)
            best = candidates[int(scores.argmax())]
            random = np.where(best[None] >= 0, rng.integers(0, 4, size=(10, 4)), -1)
            result[f"{f}:{a}:{b}"] = {
                "rule": best.tolist(),
                "random": random.tolist(),
                "calibration_contexts": contexts,
                "score": float(scores.max()),
                "candidates": len(candidates),
            }
    return result


def code_program(ids):
    values = F.one_hot(ids.long(), 4).float()
    return Program(
        values, torch.ones(values.shape[:2], device=values.device, dtype=torch.bool), "discrete"
    )


def cached_logits(consumer, features, candidates, codes):
    visual = features[candidates]
    goal = consumer.goal(F.one_hot(codes.long(), 4).float().flatten(1))[:, None].expand(-1, 7, -1)
    return consumer.score(torch.cat((visual, goal, visual * goal), -1)).squeeze(-1)
