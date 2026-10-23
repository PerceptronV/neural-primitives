"""Support-only export and pair-level Transformer representations."""

import torch
from torch import nn

from language_regularisation.common.interfaces import Producer

from .attention import Encoder, Positions
from .channel import check_observations


class ExportableProducer(Producer):
    def export(self, support_x, support_y):
        if self.training:
            raise ValueError("Export requires eval mode, to freeze all stochastic choices")
        with torch.no_grad():
            return (
                self(support_x, support_y)
                .detached()
                .validate(hard=self.config.channel == "discrete")
            )

    def validate_support(self, support_x, support_y):
        check_observations(support_x, self.config, 3)
        check_observations(support_y, self.config, 3)
        if support_x.shape != support_y.shape or support_x.shape[1] < 1:
            raise ValueError("Supports must have matching nonempty B,S,T shapes")


class PairStateEncoder(nn.Module):
    def __init__(self, config, slots):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(slots, config.width) * 0.02)
        self.types = nn.Parameter(torch.randn(2, config.width) * 0.02)
        self.positions = Positions(config.width, config.max_observation_length)
        self.encoder = Encoder(config, config.encoder_layers)

    def forward(self, source, target, source_padding=None, target_padding=None):
        batch = source.shape[0]
        slots = self.slots.unsqueeze(0).expand(batch, -1, -1)
        x = self.positions(source) + self.types[0]
        y = self.positions(target) + self.types[1]
        combined = torch.cat((slots, x, y), dim=1)
        padding = None
        if source_padding is not None:
            padding = torch.cat(
                (
                    torch.zeros(batch, slots.shape[1], dtype=torch.bool, device=x.device),
                    source_padding,
                    target_padding,
                ),
                dim=1,
            )
        return self.encoder(combined, padding)[:, : slots.shape[1]]
