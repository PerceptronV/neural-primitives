"""Raw-specification conditional prediction, an explicitly unbottlenecked control."""

import torch
from torch import nn

from .attention import Block, Encoder, Positions
from .channel import check_observations


class DirectConditionalPredictor(nn.Module):
    """Predict a query output while attending directly to grouped support pairs.

    This baseline deliberately has no Program interface. It receives the same
    support evidence as the producer and the same query input as the consumer,
    but its support representations are not transmitted through a hard channel.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.observation_vocab, config.width)
        self.types = nn.Parameter(torch.randn(3, config.width) * 0.02)
        self.positions = Positions(config.width, config.max_observation_length)
        self.support_encoder = Encoder(config, config.encoder_layers)
        self.query_encoder = Encoder(config, config.encoder_layers)
        self.decoder = nn.ModuleList(
            Block(config, cross=True) for _ in range(config.executor_layers)
        )
        self.readout = nn.Linear(config.width, config.observation_vocab)

    def forward(self, support_x, support_y, query_x):
        check_observations(support_x, self.config, 3)
        check_observations(support_y, self.config, 3)
        check_observations(query_x, self.config, 2)
        if support_x.shape != support_y.shape or support_x.shape[0] != query_x.shape[0]:
            raise ValueError("Mismatched support/query batch shapes")
        batch, supports, length = support_x.shape
        if supports < 1:
            raise ValueError("At least one support pair is required")
        x, y = support_x.reshape(-1, length), support_y.reshape(-1, length)
        pair = torch.cat(
            (
                self.positions(self.embedding(x)) + self.types[0],
                self.positions(self.embedding(y)) + self.types[1],
            ),
            dim=1,
        )
        mask = torch.cat((x.eq(self.config.pad_id), y.eq(self.config.pad_id)), dim=1)
        memory = self.support_encoder(pair, mask).reshape(batch, supports * 2 * length, -1)
        memory_mask = mask.reshape(batch, supports * 2 * length)
        state = self.query_encoder(
            self.positions(self.embedding(query_x)) + self.types[2], query_x.eq(self.config.pad_id)
        )
        for layer in self.decoder:
            state = layer(state, memory=memory, memory_padding=memory_mask)
        return self.readout(state)
