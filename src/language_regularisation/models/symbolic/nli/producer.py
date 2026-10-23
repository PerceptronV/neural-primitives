"""Paper-based NLI pair encoding and pre-head evidence pooling."""

import torch
from torch import nn

from language_regularisation.common.interfaces import Program

from ..shared.channel import channel_values
from ..shared.producer import ExportableProducer, PairStateEncoder


class NLIProducer(ExportableProducer):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.observation_vocab, config.width)
        self.pair_encoder = PairStateEncoder(config, config.program_length)
        self.head = nn.Linear(config.width, config.channel_width)

    def support_embeddings(self, support_x, support_y):
        self.validate_support(support_x, support_y)
        batch, supports, length = support_x.shape
        x, y = support_x.reshape(-1, length), support_y.reshape(-1, length)
        encoded = self.pair_encoder(
            self.embedding(x), self.embedding(y), x.eq(self.config.pad_id), y.eq(self.config.pad_id)
        )
        return encoded.reshape(batch, supports, self.config.program_length, self.config.width).mean(
            1
        )

    def from_embeddings(self, embeddings):
        values, diagnostics = channel_values(
            self.head(embeddings), self.config, training=self.training
        )
        mask = torch.ones(values.shape[:2], dtype=torch.bool, device=values.device)
        return Program(values, mask, self.config.channel, diagnostics)

    def forward(self, support_x, support_y):
        return self.from_embeddings(self.support_embeddings(support_x, support_y))
