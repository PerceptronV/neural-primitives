"""Matched visual generators and whole-message/shared/slot-specific interpreters."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from experiments.object_selection.model import Vision
from language_regularisation.common.provenance import seed_for


def hard_forward_channel(probabilities):
    """Exactly one-hot forward, identity gradient to relaxed probabilities."""
    categorical = F.one_hot(probabilities.argmax(-1), probabilities.shape[-1]).to(probabilities)
    return categorical + (probabilities - probabilities.detach())


class Generator(nn.Module):
    def __init__(self, seed: int, slots=4, vocabulary=16):
        super().__init__()
        self.slots, self.vocabulary = slots, vocabulary
        with torch.random.fork_rng():
            torch.manual_seed(seed_for("visual-nli-generator", seed))
            self.vision = Vision()
            self.head = nn.Linear(64, slots * vocabulary)
        self.normalise = nn.LayerNorm(vocabulary, eps=1e-4, elementwise_affine=False)

    def logits(self, goals):
        return self.normalise(
            self.head(self.vision(goals)).reshape(-1, self.slots, self.vocabulary)
        )

    def forward(self, goals, temperature=1.0, hard=False, noise=None):
        logits = self.logits(goals)
        if noise is not None:
            logits = logits + noise
        q = (logits / temperature).softmax(-1)
        if hard:
            return F.one_hot(q.argmax(-1), self.vocabulary).to(q)
        return q


class Interpreter(nn.Module):
    """Shared execution sums log predicate evidence; no learned order/loop claim.

    Whole-message scoring is the existing two-layer goal MLP+candidate scorer.
    Shared/slot dictionaries differ only by tying; equal initial functions.
    """

    def __init__(self, mode: str, seed: int, slots=4, vocabulary=16):
        super().__init__()
        if mode not in ("whole", "shared", "slot_specific", "pooled"):
            raise ValueError(mode)
        self.mode, self.slots, self.vocabulary = mode, slots, vocabulary
        with torch.random.fork_rng():
            torch.manual_seed(seed_for("visual-nli-consumer-vision", seed))
            self.vision = Vision()
            torch.manual_seed(seed_for("visual-nli-consumer-score", seed))
            self.score = nn.Sequential(nn.Linear(192, 64), nn.ReLU(), nn.Linear(64, 1))
            torch.manual_seed(seed_for("visual-nli-consumer-code", seed))
            if mode == "whole":
                self.goal = nn.Sequential(
                    nn.Linear(slots * vocabulary, 64), nn.ReLU(), nn.Linear(64, 64)
                )
            else:
                initial = torch.randn(vocabulary, 64) / 8
                self.dictionary = nn.Parameter(
                    initial if mode in ("shared", "pooled") else initial[None].repeat(slots, 1, 1)
                )

    def potentials(self, visual, program):
        if self.mode == "whole":
            goal = self.goal(program.flatten(1))[:, None].expand(-1, visual.shape[1], -1)
            return self.score(torch.cat((visual, goal, visual * goal), -1)).squeeze(-1)[:, None]
        if self.mode in ("shared", "pooled"):
            words = program @ self.dictionary
        else:
            words = torch.einsum("blv,lvd->bld", program, self.dictionary)
        if self.mode == "pooled":
            goal = words.mean(1)[:, None].expand(-1, visual.shape[1], -1)
            return self.score(torch.cat((visual, goal, visual * goal), -1)).squeeze(-1)[:, None]
        v = visual[:, None].expand(-1, self.slots, -1, -1)
        g = words[:, :, None].expand(-1, -1, visual.shape[1], -1)
        return self.score(torch.cat((v, g, v * g), -1)).squeeze(-1)

    def from_features(self, visual, program, temperature=1.0, trace=False):
        potentials = self.potentials(visual, program)
        # Mean preserves score scale across a four-slot and whole-message interface.
        increment = potentials / (temperature * potentials.shape[1])
        logits = increment.sum(1)
        if trace:
            return logits, increment.cumsum(1).softmax(-1)
        return logits

    def forward(self, candidates, program, temperature=1.0, trace=False):
        b, n = candidates.shape[:2]
        visual = self.vision(candidates.flatten(0, 1)).reshape(b, n, 64)
        return self.from_features(visual, program, temperature, trace)
