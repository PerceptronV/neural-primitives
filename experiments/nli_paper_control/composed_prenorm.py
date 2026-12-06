"""Current local composition NLI. The historical 11010 checkpoint class stays separate."""
import math

import torch
from torch import nn

from experiments.nli_paper_control.composed_local import LocalCompositionNLI


class PreNormTransition(nn.Module):
    """Reuse the local executor's layers and sampled weights, changing residual order."""

    def __init__(self, block):
        super().__init__()
        self.attention = block.attention
        self.norm1 = block.norm1
        self.feedforward = block.feedforward
        self.norm2 = block.norm2

    def forward(self, state):
        normalised = self.norm1(state)
        state = state + self.attention(normalised, normalised)
        return state + self.feedforward(self.norm2(state))


class PreNormCompositionNLI(LocalCompositionNLI):
    def __init__(self, *, d_value_std=0.02, d_instruction_std=0.02, **architecture):
        if any(not math.isfinite(s) or s <= 0 for s in (d_value_std, d_instruction_std)):
            raise ValueError("Embedding initialisation scales must be finite and positive")
        super().__init__(**architecture)
        # A strict load into the historical post-norm model must fail.
        self.register_buffer("prenorm_version", torch.tensor(1))
        self.consumer.transition = nn.ModuleList(
            PreNormTransition(block) for block in self.consumer.transition
        )
        with torch.no_grad():
            self.consumer.embedding.mul_(d_value_std / 0.02)
            self.consumer.control.embedding.mul_(d_instruction_std / 0.02)
