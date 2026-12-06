"""A matched neural list transducer with discrete addressing and rotation instructions.

A program selects a periodic latent register, initial-state token, addressing
mode, and instruction sequence. Both registers and every instruction and
address are available to every example. No corpus identity reaches inference.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

RINGS = (100, 256)
SIZE = 16


def angle(v):
    return torch.atan2(v[..., 1], v[..., 0]) / (2 * math.pi)


def circle(x):
    return torch.stack(((2 * math.pi * x).cos(), (2 * math.pi * x).sin()), -1)


def step(state, gate):
    x, y = state.unbind(-1)
    c, s = gate.unbind(-1)
    return torch.stack((x * c - y * s, x * s + y * c), -1)


class Transducer(nn.Module):
    def __init__(self, vocab=48):
        super().__init__()
        self.vocab = vocab
        self.transition = nn.Parameter(torch.randn(2, vocab, 257, 2))
        self.initial = nn.Parameter(torch.randn(2, 256, 2))
        self.readout = nn.Parameter(torch.randn(2, 256, 2))
        self.sense = nn.Parameter(torch.randn(2, 256, 2))
        self.embedding = nn.Embedding(vocab + 1, 32)
        self.position = nn.Embedding(SIZE, 12)
        self.register = nn.Embedding(2, 8)
        self.recurrent = nn.GRU(52, 48, batch_first=True)
        self.next = nn.Linear(48, vocab)
        self.initial_prior = nn.Parameter(torch.zeros(2, 256))

    def logits(self, words, mode):
        prev = F.pad(words[:, :-1], (1, 0), value=self.vocab)
        features = torch.cat(
            (
                self.embedding(prev),
                self.position.weight.expand(len(words), -1, -1),
                self.register(mode)[:, None].expand(-1, words.shape[1], -1),
            ),
            dim=-1,
        )
        return self.next(self.recurrent(features)[0])

    @torch.no_grad()
    def beam(self, mode, width):
        device = self.transition.device
        m = self.register.weight[mode]
        seq = torch.empty(1, 0, dtype=torch.long, device=device)
        prev = torch.full((1,), self.vocab, device=device)
        lp = self.transition.new_zeros(1)
        h = None
        for t in range(SIZE):
            f = torch.cat(
                (
                    self.embedding(prev),
                    self.position.weight[t].expand(len(prev), -1),
                    m.expand(len(prev), -1),
                ),
                -1,
            )
            state, h = self.recurrent(f[:, None], h)
            lp, parent = (
                (lp[:, None] + self.next(state[:, 0]).log_softmax(-1))
                .flatten()
                .topk(min(width, len(seq) * self.vocab))
            )
            prev = parent % self.vocab
            seq = torch.cat((seq[parent // self.vocab], prev[:, None]), -1)
            h = h[:, parent // self.vocab].contiguous()
        return seq, lp

    def execute(self, mode, start, words, arguments):
        state = F.normalize(self.initial[mode, start], dim=-1)
        for w, v in zip(words.unbind(-1), arguments.unbind(-1)):
            state = step(state, F.normalize(self.transition[mode, w, v], dim=-1))
        read = F.normalize(self.readout, dim=-1)
        logits = (read[mode] * state[:, None]).sum(-1)
        logits[:, 100:] = logits[:, 100:].masked_fill((mode == 0)[:, None], -torch.inf)
        return logits.argmax(-1)
