"""Random-initialised visual features; no pretrained weights or category labels."""

import math

import torch
from torch import nn


class VisualCNN(nn.Sequential):
    def __init__(self):
        layers = []
        previous = 3
        for width in (32, 64, 128, 256):
            layers.extend(
                (
                    nn.Conv2d(previous, width, 3, stride=2, padding=1),
                    nn.GroupNorm(8, width),
                    nn.GELU(),
                )
            )
            previous = width
        super().__init__(*layers)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1:] != (3, 128, 128):
            raise ValueError("Expected B x 3 x 128 x 128 full-frame RGB")
        return super().forward(image)


def spatial_position(width=256, height=8, columns=8):
    if width % 4:
        raise ValueError("2D sinusoidal encoding requires width divisible by four")
    scale = torch.exp(torch.arange(width // 4) * (-math.log(10000) / (width // 4)))
    y, x = torch.meshgrid(torch.arange(height), torch.arange(columns), indexing="ij")
    return torch.cat(
        [
            (c.flatten()[:, None] * scale).sin()
            if trig == 0
            else (c.flatten()[:, None] * scale).cos()
            for c in (x, y)
            for trig in (0, 1)
        ],
        dim=-1,
    )
