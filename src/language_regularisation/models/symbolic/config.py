"""Explicit architecture choices for the benchmark-v1 symbolic extensions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SymbolicConfig:
    observation_vocab: int
    pad_id: int = 0
    max_observation_length: int = 64
    width: int = 128
    heads: int = 8
    feedforward: int = 512
    encoder_layers: int = 2
    executor_layers: int = 2
    alphabet_size: int = 64
    program_length: int = 16
    channel: str = "discrete"
    continuous_dim: int = 64
    consumer_mode: str = "workspace"
    temperature: float = 1.0
    skip_id: int = 0
    grounding_weight: float = 0.0
    length_penalty: float = 1.0
    hard_grounding: bool = False
    detach_reference_state: bool = False
    categorical_state: str = "soft"
    sample_relaxed: bool = False
    neo_quantizer: str = "categorical"
    neo_vq_commitment_weight: float = 0.25

    def __post_init__(self):
        positive = (
            "observation_vocab",
            "max_observation_length",
            "width",
            "heads",
            "feedforward",
            "encoder_layers",
            "executor_layers",
            "alphabet_size",
            "program_length",
            "continuous_dim",
        )
        for name in positive:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.width % self.heads or self.width % 2:
            raise ValueError("width must be even and divisible by heads")
        if not 0 <= self.pad_id < self.observation_vocab:
            raise ValueError("pad_id outside observation vocabulary")
        if not 0 <= self.skip_id < self.alphabet_size:
            raise ValueError("skip_id outside alphabet")
        if self.channel not in {"discrete", "continuous", "relaxed"}:
            raise ValueError("Unknown channel")
        if self.consumer_mode not in {"workspace", "categorical", "whole"}:
            raise ValueError("Unknown consumer mode")
        if self.categorical_state not in {"soft", "hard"}:
            raise ValueError("Unknown categorical state")
        if self.neo_quantizer not in {"categorical", "normalized_vq"}:
            raise ValueError("Unknown NEO quantizer")
        if self.neo_quantizer == "normalized_vq" and self.channel != "discrete":
            raise ValueError("Original-objective NEO VQ requires discrete symbols")
        if self.neo_vq_commitment_weight < 0:
            raise ValueError("Negative VQ commitment weight")
        if self.temperature <= 0 or self.length_penalty <= 0 or self.grounding_weight < 0:
            raise ValueError("Invalid temperature, length score or grounding weight")

    @property
    def channel_width(self):
        return self.continuous_dim if self.channel == "continuous" else self.alphabet_size
