import torch
from torch import nn

from language_regularisation.common.interfaces import Producer, Program, straight_through

from .vision import VisualCNN, spatial_position


class ExemplarProducer(Producer):
    def __init__(self, alphabet=4, slots=3, channel="discrete", temperature=1.0):
        super().__init__()
        if channel not in {"discrete", "continuous", "relaxed"}:
            raise ValueError("Unknown channel")
        self.alphabet = alphabet
        self.slots = slots
        self.channel = channel
        self.temperature = temperature
        self.cnn = VisualCNN()
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.head = nn.Sequential(nn.Linear(4096, 256), nn.GELU(), nn.Linear(256, slots * alphabet))

    def forward(self, exemplar):
        raw = self.head(self.pool(self.cnn(exemplar)).flatten(1)).reshape(
            -1, self.slots, self.alphabet
        )
        if self.channel == "discrete":
            values = straight_through(raw, self.temperature)
        elif self.channel == "relaxed":
            values = raw.softmax(-1)
        else:
            values = raw  # unrestricted controls, not a mixture over symbol choices
        return Program(
            values,
            torch.ones(values.shape[:2], dtype=torch.bool, device=values.device),
            self.channel,
        )


class DirectExemplarProducer(Producer):
    """Full spatial visual features for the separately labelled direct upper bound."""

    def __init__(self):
        super().__init__()
        self.cnn = VisualCNN()
        self.register_buffer("position", spatial_position())

    def forward(self, exemplar):
        value = self.cnn(exemplar).flatten(2).transpose(1, 2) + self.position
        return Program(
            value, torch.ones(value.shape[:2], dtype=torch.bool, device=value.device), "continuous"
        )


class OracleFactorProducer(Producer):
    """Explicit supplied-factor diagnostic. Never selected by the default adapter."""

    def forward(self, factors):
        if (
            factors.ndim != 2
            or factors.shape[1] != 3
            or factors.dtype != torch.long
            or not ((factors >= 0) & (factors < 4)).all()
        ):
            raise ValueError("Oracle control requires explicit B x 3 integer factor labels")
        values = torch.nn.functional.one_hot(factors, 4).float()
        return Program(
            values, torch.ones(factors.shape, dtype=torch.bool, device=factors.device), "discrete"
        )
