"""Mathematical attention supports double backward on CPU and CUDA.

No fused scaled-dot-product kernels, in-place state updates or running statistics.
"""

import math

import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.dimension = heads, width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def forward(self, query, memory, padding=None):
        batch, length, width = query.shape

        def split(tensor):
            return tensor.reshape(batch, -1, self.heads, self.dimension).transpose(1, 2)

        q, k, v = split(self.query(query)), split(self.key(memory)), split(self.value(memory))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dimension)
        if padding is not None:
            scores = scores.masked_fill(padding[:, None, None, :], torch.finfo(scores.dtype).min)
        weights = scores.softmax(-1)
        attended = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        return self.output(attended)


class Block(nn.Module):
    def __init__(self, config, cross=False):
        super().__init__()
        self.attention = Attention(config.width, config.heads)
        self.norm1 = nn.LayerNorm(config.width)
        self.cross = Attention(config.width, config.heads) if cross else None
        self.cross_norm = nn.LayerNorm(config.width) if cross else None
        self.feedforward = nn.Sequential(
            nn.Linear(config.width, config.feedforward),
            nn.GELU(),
            nn.Linear(config.feedforward, config.width),
        )
        self.norm2 = nn.LayerNorm(config.width)

    def forward(self, x, padding=None, memory=None, memory_padding=None):
        x = self.norm1(x + self.attention(x, x, padding))
        if self.cross is not None:
            x = self.cross_norm(x + self.cross(x, memory, memory_padding))
        return self.norm2(x + self.feedforward(x))


class Encoder(nn.Module):
    def __init__(self, config, layers):
        super().__init__()
        self.layers = nn.ModuleList(Block(config) for _ in range(layers))

    def forward(self, x, padding=None):
        for layer in self.layers:
            x = layer(x, padding)
        return x


class Positions(nn.Module):
    def __init__(self, width, maximum):
        super().__init__()
        position = torch.arange(maximum).float().unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000.0) / width))
        angles = position * frequencies
        self.register_buffer("table", torch.stack((angles.sin(), angles.cos()), -1).flatten(1))

    def forward(self, x):
        if x.shape[1] > self.table.shape[0]:
            raise ValueError("Observation or program exceeds configured length")
        return x + self.table[: x.shape[1]].to(x.dtype)
