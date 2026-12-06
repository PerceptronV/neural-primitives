"""A domain-blind neural program generator and recurrent sequence interpreter."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import PAD, WIDTH


class Layer(nn.Module):
    def __init__(self, width, heads, cross=False):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.mem_norm = nn.LayerNorm(width) if cross else None
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, width * 2)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.GELU(), nn.Linear(3 * width, width)
        )

    def forward(self, state, memory=None):
        z = self.norm(state)
        m = z if memory is None else self.mem_norm(memory)

        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

        k, v = self.kv(m).chunk(2, -1)
        out = (
            F.scaled_dot_product_attention(heads(self.q(z)), heads(k), heads(v))
            .transpose(1, 2)
            .reshape_as(state)
        )
        state = state + self.proj(out)
        return state + self.ff(state)


class Symbols(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(258, width)
        t = torch.arange(258).float()[:, None]
        bits = ((t.long() >> torch.arange(8)) & 1).float()
        angles = (
            t
            * 2
            * math.pi
            / torch.tensor([2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 10.0, 100.0])
        )
        self.register_buffer("features", torch.cat([bits, angles.sin(), angles.cos(), t / 256], -1))
        self.numeric = nn.Linear(self.features.shape[-1], width)

    def forward(self, tokens):
        return self.embed(tokens) + self.numeric(self.features[tokens])


class Generator(nn.Module):
    def __init__(self, width, heads, slots, vocab):
        super().__init__()
        self.symbol = Symbols(width)
        self.position = nn.Parameter(torch.randn(WIDTH, width) * 0.1)
        self.combine = nn.Linear(2 * width, width)
        self.encoder = Layer(width, heads)
        self.slots = nn.Parameter(torch.randn(slots, width) * 0.2)
        self.collect = Layer(width, heads, True)
        self.compose = Layer(width, heads)
        self.logits = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab))

    def forward(self, x, y, hard=False):
        b, s, w = x.shape
        evidence = self.combine(torch.cat((self.symbol(x), self.symbol(y)), -1)) + self.position
        evidence = self.encoder(evidence.reshape(b * s, w, -1)).reshape(b, s * w, -1)
        slots = self.compose(self.collect(self.slots.expand(b, -1, -1), evidence))
        logits = self.logits(slots)
        p = logits.softmax(-1)
        if hard:
            chosen = F.one_hot(logits.argmax(-1), logits.shape[-1]).to(p)
            p = p + (chosen - p).detach()
        return p


class Interpreter(nn.Module):
    def __init__(self, width, heads, slots, vocab):
        super().__init__()
        self.lexicon = nn.Parameter(torch.randn(vocab, width) * 0.2)
        self.slots = nn.Parameter(torch.randn(slots, width) * 0.1)
        self.position = nn.Parameter(torch.randn(WIDTH, width) * 0.1)
        self.symbol = Symbols(width)
        self.mix = Layer(width, heads)
        self.execute = Layer(width, heads, True)
        self.classify = nn.Linear(width, 257)
        self.gate = nn.Linear(width, 1)
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.final = nn.LayerNorm(width)

    def forward(self, program, x, steps=3):
        memory = program @ self.lexicon + self.slots
        inp = self.symbol(x) + self.position
        state = inp
        for _ in range(steps):
            state = self.execute(self.mix(state), memory)
        state = self.final(state)
        logits = self.classify(state).float().softmax(-1)
        pointer = self.q(state) @ self.k(inp).transpose(-1, -2) / math.sqrt(state.shape[-1])
        pointer = pointer.float().masked_fill(x[:, None, :] == PAD, -torch.inf).softmax(-1)
        copy = torch.zeros_like(logits).scatter_add(
            2, x.clamp_max(256)[:, None, :].expand(-1, WIDTH, -1), pointer
        )
        gate = self.gate(state).float().sigmoid()
        return ((1 - gate) * logits + gate * copy).clamp_min(1e-12).log()


class MatchedNLI(nn.Module):
    def __init__(self, width=96, heads=4, slots=12, vocab=128):
        super().__init__()
        self.generator = Generator(width, heads, slots, vocab)
        self.interpreter = Interpreter(width, heads, slots, vocab)

    def forward(self, x, y, q, hard=False):
        return self.interpreter(self.generator(x, y, hard), q)


def objective(log_probs, targets):
    # One string, one weight. EOS contributes exactly once, including empty lists.
    per_token = F.nll_loss(log_probs.transpose(1, 2), targets, ignore_index=PAD, reduction="none")
    return (per_token.sum(-1) / targets.ne(PAD).sum(-1)).mean()
