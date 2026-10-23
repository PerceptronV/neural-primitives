"""Channel construction and consumer-owned embeddings."""

import torch
from torch import nn
from torch.nn import functional as F

from language_regularisation.common.interfaces import straight_through


def channel_values(logits, config, *, training):
    if config.channel == "continuous":
        return logits, {}
    probabilities = (logits / config.temperature).softmax(-1)
    if config.channel == "relaxed":
        values = (
            F.gumbel_softmax(logits, tau=config.temperature, hard=False, dim=-1)
            if (config.sample_relaxed and training)
            else probabilities
        )
    else:
        values = straight_through(logits, config.temperature)
    return values, {"probabilities": probabilities}


def validate_program(program, config, batch):
    program.validate(hard=program.channel == "discrete")
    if program.values.shape[0] != batch or program.values.shape[-1] != config.channel_width:
        raise ValueError("Program batch or channel width mismatch")
    # The same categorical interpreter may execute explicitly labelled relaxed
    # programs for secondary search; this never relaxes a hard-labelled message.
    categorical = {"discrete", "relaxed"}
    if program.channel != config.channel and not (
        program.channel in categorical and config.channel in categorical
    ):
        raise ValueError("Program channel differs from consumer configuration")
    if program.values.shape[1] < 1:
        raise ValueError("Program mask must be a nonempty contiguous prefix")
    if program.values.shape[1] > config.program_length:
        raise ValueError("Program exceeds configured execution budget")
    if (~program.mask[:, :-1] & program.mask[:, 1:]).any() or not program.mask[:, 0].all():
        raise ValueError("Program mask must be a nonempty contiguous prefix")


class ControlEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.channel == "continuous":
            self.projection = nn.Linear(config.continuous_dim, config.width)
        else:
            self.embedding = nn.Parameter(torch.randn(config.alphabet_size, config.width) * 0.02)

    def forward(self, values):
        if self.config.channel == "continuous":
            return self.projection(values)
        return values @ self.embedding

    def skip_probability(self, values):
        if self.config.channel == "continuous":
            return torch.zeros_like(values[..., 0])
        return values[..., self.config.skip_id]


def check_observations(observation, config, rank):
    if observation.ndim != rank or observation.dtype != torch.long:
        raise ValueError(f"Expected rank-{rank} integer observations")
    if observation.shape[-1] > config.max_observation_length or observation.shape[-1] < 1:
        raise ValueError("Observation exceeds length bound or is empty")
    if observation.numel() and (
        observation.min() < 0 or observation.max() >= config.observation_vocab
    ):
        raise ValueError("Observation token outside vocabulary")
