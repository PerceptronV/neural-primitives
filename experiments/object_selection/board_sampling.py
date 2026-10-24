"""Balanced class-cover scheduling with optional training-only loss prioritisation."""

import copy
import math
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from language_regularisation.common.interfaces import Program


def score_features(consumer, visual, program):
    code = (program.values * program.mask[..., None]).flatten(1)
    goal = consumer.goal(code)[:, None].expand(-1, visual.shape[1], -1)
    return consumer.score(torch.cat((visual, goal, visual * goal), -1)).squeeze(-1)


class BoardSampler:
    def __init__(self, manifest, seed, priority):
        self.k = manifest["candidate_count"]
        self.priority = priority
        self.rows, self.boards, self.groups, self.covers = [], [], defaultdict(list), {}
        self.cover_types = []
        weights = [
            manifest["cover_repeats"][s] * manifest["views"][i]
            for i, s in enumerate(("train_fit", "train_outer_query"))
        ]
        divisor = math.gcd(*weights)
        for split, weight in zip(("train_fit", "train_outer_query"), weights):
            rows = manifest["splits"][split]
            by_board = defaultdict(list)
            offset = len(self.rows)
            self.rows.extend(rows)
            for i, row in enumerate(rows):
                by_board[row["board"]].append(offset + i)
            for indices in by_board.values():
                candidates = self.rows[indices[0]]["candidates"]
                block = tuple(sorted(tuple(manifest["images"][i]["category"]) for i in candidates))
                key = (split, block)
                target_rows = [[] for _ in range(self.k)]
                for i in indices:
                    target_rows[self.rows[i]["target"]].append(i)
                assert all(target_rows) and len(set(map(len, target_rows))) == 1
                self.groups[key].append(len(self.boards))
                self.boards.append({"candidates": candidates, "rows": target_rows, "all": indices})
            self.covers[split] = [
                (split, tuple(tuple(c) for c in block)) for block in manifest["cover_blocks"][split]
            ]
            counts = Counter(c for _, block in self.covers[split] for c in block)
            assert len(set(counts.values())) == 1
            self.cover_types += [split] * (weight // divisor)
        assert len({len(c) for c in self.covers.values()}) == 1
        self.cover_length = len(next(iter(self.covers.values())))
        self.schedule_rng = np.random.RandomState(seed)
        self.sample_rng = np.random.RandomState(seed + 1)
        self.type_order, self.order = [], []
        self.type_offset = self.offset = 0
        self.losses = np.ones(len(self.rows), dtype=np.float64)
        self.board_losses = np.ones(len(self.boards), dtype=np.float64)
        self.target_counts = Counter()

    def refresh(self, losses):
        losses = np.asarray(losses, dtype=np.float64)
        if losses.shape != self.losses.shape or not np.isfinite(losses).all() or (losses < 0).any():
            raise ValueError("Invalid training loss scores")
        self.losses = losses.copy()
        self.board_losses = np.array([losses[b["all"]].mean() for b in self.boards])

    def choose(self, indices, scores, prioritise=None):
        if prioritise is None:
            prioritise = self.priority and self.sample_rng.rand() < 0.5
        if not prioritise:
            return int(indices[self.sample_rng.randint(len(indices))])
        weights = np.asarray(scores, dtype=np.float64) + 1e-3
        probabilities = weights / weights.sum()
        return int(self.sample_rng.choice(indices, p=probabilities))

    def next(self, board_count):
        selected, queries = [], []
        for _ in range(board_count):
            if self.offset == len(self.order):
                if self.type_offset == len(self.type_order):
                    self.type_order = list(self.schedule_rng.permutation(self.cover_types))
                    self.type_offset = 0
                split = self.type_order[self.type_offset]
                self.type_offset += 1
                cover = self.covers[split]
                self.order = [cover[i] for i in self.schedule_rng.permutation(len(cover))]
                self.offset = 0
            key = self.order[self.offset]
            self.offset += 1
            choices = self.groups[key]
            prioritise = self.priority and self.sample_rng.rand() < 0.5
            board = self.choose(choices, self.board_losses[choices], prioritise)
            selected.append(board)
            for options in sorted(
                self.boards[board]["rows"], key=lambda ids: self.rows[ids[0]]["task"]
            ):
                i = self.choose(options, self.losses[options], prioritise)
                queries.append(i)
                self.target_counts[self.rows[i]["task"]] += 1
        return np.asarray(selected), np.asarray(queries)

    def state_dict(self):
        return copy.deepcopy(
            {
                "schedule_rng": self.schedule_rng.get_state(),
                "sample_rng": self.sample_rng.get_state(),
                "type_order": self.type_order,
                "order": self.order,
                "type_offset": self.type_offset,
                "offset": self.offset,
                "losses": self.losses,
                "board_losses": self.board_losses,
                "target_counts": dict(self.target_counts),
                "priority": self.priority,
            }
        )

    def load_state_dict(self, state):
        if state["priority"] != self.priority:
            raise ValueError("Sampler condition changed")
        self.refresh(state["losses"])
        self.schedule_rng.set_state(state["schedule_rng"])
        self.sample_rng.set_state(state["sample_rng"])
        for key in ("type_order", "order", "type_offset", "offset"):
            setattr(self, key, copy.deepcopy(state[key]))
        self.target_counts = Counter(state["target_counts"])


def grouped_prediction(p, c, bank, sampler, boards, queries):
    device = bank.device
    candidate_ids = torch.tensor(
        [sampler.boards[int(b)]["candidates"] for b in boards], device=device
    )
    goal_ids = torch.tensor([sampler.rows[int(i)]["goal"] for i in queries], device=device)
    targets = torch.tensor([sampler.rows[int(i)]["target"] for i in queries], device=device)
    visual = c.vision(bank[candidate_ids].flatten(0, 1)).reshape(len(boards), sampler.k, -1)
    visual = visual.repeat_interleave(sampler.k, dim=0)
    z = p(bank[goal_ids]).validate(hard=True)
    return score_features(c, visual, z), targets


def training_losses(p, c, bank, sampler):
    """Ephemeral inference features; return only losses for sampling across updates."""
    goals = torch.tensor([r["goal"] for r in sampler.rows], device=bank.device)
    candidates = torch.tensor([r["candidates"] for r in sampler.rows], device=bank.device)
    targets = torch.tensor([r["target"] for r in sampler.rows], device=bank.device)
    was_p, was_c = p.training, c.training
    p.eval()
    c.eval()
    with torch.inference_mode():
        values = torch.zeros((len(bank), p.slots, p.alphabet), device=bank.device)
        features = torch.zeros((len(bank), 64), device=bank.device)
        for indices in goals.unique().split(256):
            values[indices] = p(bank[indices]).values
        for indices in candidates.unique().split(256):
            features[indices] = c.vision(bank[indices])
        losses = []
        for start in range(0, len(goals), 2048):
            ids = goals[start : start + 2048]
            z = Program(
                values[ids], torch.ones((len(ids), p.slots), device=bank.device, dtype=torch.bool)
            )
            scores = score_features(c, features[candidates[start : start + 2048]], z)
            losses.append(
                F.cross_entropy(scores, targets[start : start + 2048], reduction="none").cpu()
            )
        result = torch.cat(losses).numpy().copy()
    p.train(was_p)
    c.train(was_c)
    return result
