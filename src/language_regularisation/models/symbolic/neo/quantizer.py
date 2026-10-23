"""Normalised VQ control with parameter learning and a mutation-free forward.

This follows source GridWorld-style sampling and identity STE, but deliberately
uses optimiser codebook updates instead of the source arithmetic adapter's EMA.
"""

import torch
from torch import nn
from torch.nn import functional as F


class NormalisedVQControl(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Parameter(torch.empty(config.alphabet_size, config.width))
        nn.init.uniform_(self.embedding, -1 / config.alphabet_size, 1 / config.alphabet_size)

    def forward(self, values):
        return values @ F.normalize(self.embedding, dim=-1)

    def skip_probability(self, values):
        # Retain the benchmark adapter's declared skip token for compatible replay.
        return values[..., self.config.skip_id]

    def quantise(self, latent, *, training):
        normalised = F.normalize(latent, dim=-1)
        codebook = F.normalize(self.embedding, dim=-1)
        distances = (normalised[:, None] - codebook[None]).square().sum(-1)
        probabilities = (-distances / self.config.temperature).softmax(-1)
        indices = (
            torch.multinomial(probabilities, 1).squeeze(-1) if training else distances.argmin(-1)
        )
        symbols = F.one_hot(indices, self.config.alphabet_size).to(latent)
        selected = F.embedding(indices, codebook)
        vector = normalised + (selected - normalised).detach()
        commitment = (normalised - selected.detach()).square().mean(-1)
        codebook_loss = (selected - normalised.detach()).square().mean(-1)
        return (
            symbols,
            vector,
            {
                "probabilities": probabilities,
                "commitment": commitment,
                "codebook": codebook_loss,
                "quantizer": self.config.neo_vq_commitment_weight * commitment + codebook_loss,
            },
        )
