"""Unfused attention supports second derivatives through consumer updates."""

from torch import nn


class EncoderLayer(nn.Module):
    def __init__(self, width=256, heads=8, feedforward=1024, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(width, feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward, width),
        )
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, padding=None):
        x = self.norm1(
            x + self.drop(self.attention(x, x, x, key_padding_mask=padding, need_weights=True)[0])
        )
        return self.norm2(x + self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, width=256, heads=8, feedforward=1024, dropout=0.1):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(
            width, heads, dropout=dropout, batch_first=True
        )
        self.ff = nn.Sequential(
            nn.Linear(width, feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward, width),
        )
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(3)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, padding=None):
        x = self.norms[0](x + self.drop(self.self_attention(x, x, x, need_weights=True)[0]))
        x = self.norms[1](
            x
            + self.drop(
                self.cross_attention(
                    x, memory, memory, key_padding_mask=padding, need_weights=True
                )[0]
            )
        )
        return self.norms[2](x + self.drop(self.ff(x)))
