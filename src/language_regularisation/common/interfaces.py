"""The only producer-to-consumer communication object. See SPEC I3–I6."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn


@dataclass
class Program:
    values: Tensor  # [batch, slots, alphabet] one-hot, or unrestricted continuous controls
    mask: Tensor  # [batch, slots], bool: active steps
    channel: str = "discrete"
    diagnostics: dict[str, Tensor] = field(default_factory=dict)  # never consumer inputs

    def detached(self):
        return Program(self.values.detach(), self.mask.detach(), self.channel)

    def index(self, index):
        return Program(self.values[index], self.mask[index], self.channel)

    @property
    def ids(self):
        if self.channel != "discrete":
            raise ValueError("Continuous controls have no symbol identities")
        return self.values.argmax(-1)

    def validate(self, hard=True):
        if self.values.ndim != 3 or self.mask.shape != self.values.shape[:2]:
            raise ValueError("Program shape must be B x L x V with B x L mask")
        if self.mask.dtype != torch.bool or not torch.isfinite(self.values).all():
            raise ValueError("Invalid mask or non-finite channel")
        if self.channel == "discrete" and hard:
            v = self.values.detach()
            if not torch.allclose(
                v, torch.nn.functional.one_hot(v.argmax(-1), v.shape[-1]).to(v), atol=1e-6, rtol=0
            ):
                raise ValueError("Hard channel contains a probability side channel")
        if self.channel not in {"discrete", "continuous", "relaxed"}:
            raise ValueError("Unknown channel")
        return self


class Producer(nn.Module, ABC):
    @abstractmethod
    def forward(self, *evidence: Tensor) -> Program:
        """Induce a code using evidence only, with no query targets."""


class Consumer(nn.Module, ABC):
    @abstractmethod
    def forward(self, *inputs) -> Tensor:
        """Predict from own observations and Program values/mask only."""


def straight_through(logits: Tensor, temperature: float = 1.0) -> Tensor:
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    p = torch.softmax(logits / temperature, -1)
    h = torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).to(p)
    return h - p.detach() + p
