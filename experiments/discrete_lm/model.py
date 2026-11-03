"""Causal LM port of the sibling full-width categorical mechanism.

All variants share corrected token-axis RoPE, single-output-projection attention,
SwiGLU, untied vocabulary embeddings and all-position next-token prediction.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        # Keep reduction stable in BF16; retain double precision in guard tests.
        y = x.float() if x.dtype in (torch.bfloat16, torch.float16) else x
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)
        return y.to(x.dtype) * self.weight.to(x.dtype)


def rotate_tokens(x, cos, sin):
    """x is [batch, heads, TOKENS, features]; rotations explicitly index tokens."""
    cos, sin = cos[: x.shape[2]].to(x.dtype), sin[: x.shape[2]].to(x.dtype)
    pair = x.unflatten(-1, (-1, 2))
    a, b = pair[..., 0], pair[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, heads, context, rope_base):
        super().__init__()
        if width % heads or (width // heads) % 2:
            raise ValueError("Even integral head width required")
        self.heads, self.head_width = heads, width // heads
        self.norm = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        angles = torch.outer(
            torch.arange(context).float(),
            rope_base ** (-torch.arange(0, self.head_width, 2).float() / self.head_width),
        )
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        q, k, v = [a.reshape(b, t, self.heads, self.head_width).transpose(1, 2) for a in (q, k, v)]
        q = rotate_tokens(q, self.cos, self.sin)
        k = rotate_tokens(k, self.cos, self.sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, d))


class Block(nn.Module):
    def __init__(self, width, heads, ff_width, context, rope_base):
        super().__init__()
        self.attn = Attention(width, heads, context, rope_base)
        self.norm = RMSNorm(width)
        self.up = nn.Linear(width, 2 * ff_width, bias=False)
        self.down = nn.Linear(ff_width, width, bias=False)

    def forward(self, x):
        x = x + self.attn(x)
        gate, value = self.up(self.norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class CategoricalState(nn.Module):
    def __init__(self, width, alphabet, temperature, hard):
        super().__init__()
        if alphabet < 2 or temperature <= 0:
            raise ValueError("Invalid categorical alphabet/temperature")
        self.width, self.alphabet = width, alphabet
        self.temperature, self.hard = temperature, hard
        self.to_logits = nn.Linear(width, width * alphabet, bias=False)

    def probabilities(self, x):
        logits = self.to_logits(x).unflatten(-1, (self.width, self.alphabet))
        if logits.dtype in (torch.bfloat16, torch.float16):
            logits = logits.float()
        scores = F.layer_norm(logits, (self.alphabet,), eps=1e-4)
        return F.softmax(scores / self.temperature, dim=-1)

    def forward(self, x):
        probabilities = self.probabilities(x)
        if not self.hard:
            return probabilities
        hard = F.one_hot(probabilities.argmax(-1), self.alphabet).to(probabilities.dtype)
        return hard + (probabilities - probabilities.detach())


class Boundary(nn.Module):
    def __init__(self, width, alphabet, temperature, hard):
        super().__init__()
        self.state = CategoricalState(width, alphabet, temperature, hard)
        self.embed = nn.Linear(width * alphabet, width, bias=False)

    def forward(self, x):
        return self.embed(self.state(x).flatten(-2))


class LanguageModel(nn.Module):
    def __init__(self, spec, variant):
        super().__init__()
        if variant not in ("hard", "soft", "continuous"):
            raise ValueError("Unknown model variant")
        self.spec, self.variant = dict(spec), variant
        width = spec["width"]
        ff = spec["continuous_ff_width"] if variant == "continuous" else spec["ff_width"]
        self.embedding = nn.Embedding(spec["vocab_size"], width)
        self.blocks = nn.ModuleList(
            [
                Block(width, spec["heads"], ff, spec["context"], spec["rope_base"])
                for _ in range(spec["depth"])
            ]
        )
        self.boundaries = (
            nn.ModuleList(
                [
                    Boundary(width, spec["alphabet"], spec["temperature"], variant == "hard")
                    for _ in self.blocks
                ]
            )
            if variant != "continuous"
            else nn.ModuleList()
        )
        self.norm = RMSNorm(width)
        self.head = nn.Linear(width, spec["vocab_size"], bias=False)
        self.apply(self._initialise)
        with torch.no_grad():
            for block in self.blocks:
                block.attn.out.weight.mul_(1 / math.sqrt(2 * spec["depth"]))
                block.down.weight.mul_(1 / math.sqrt(2 * spec["depth"]))

    @staticmethod
    def _initialise(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens, targets=None):
        x = self.embedding(tokens)
        for index, block in enumerate(self.blocks):
            x = block(x)
            if self.variant != "continuous":
                x = self.boundaries[index](x)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        return F.cross_entropy(
            logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum"
        )


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
