"""Independent sequential, categorical-state and whole-program consumers."""

import torch
from torch import nn
from torch.nn import functional as F

from language_regularisation.common.interfaces import Consumer, straight_through

from .attention import Block, Encoder, Positions
from .channel import ControlEmbedding, check_observations, validate_program


class ObservationEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.observation_vocab, config.width)
        self.positions = Positions(config.width, config.max_observation_length)
        self.transformer = Encoder(config, config.encoder_layers)

    def forward(self, tokens):
        check_observations(tokens, self.config, 2)
        return self.transformer(
            self.positions(self.embedding(tokens)), tokens.eq(self.config.pad_id)
        )


class WorkspaceConsumer(Consumer):
    """State and a retained input bank; no source-intermediate supervision."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = ObservationEncoder(config)
        self.control = ControlEmbedding(config)
        self.transition = nn.ModuleList(
            Block(config, cross=True) for _ in range(config.executor_layers)
        )
        self.readout = nn.Linear(config.width, config.observation_vocab)

    def encode(self, x):
        return self.encoder(x)

    def advance(self, state, initial, values, *, embedded_control=None):
        # Producer-internal VQ identity STE may supply an embedded control. Public
        # consumer replay still accepts only Program values and owns its embedding.
        control = self.control(values) if embedded_control is None else embedded_control
        memory = torch.cat((initial, control[:, None, :]), dim=1)
        candidate = state
        for layer in self.transition:
            candidate = layer(candidate, memory=memory)
        skip = self.control.skip_probability(values)[:, None, None]
        return skip * state + (1 - skip) * candidate

    def decode(self, state):
        return self.readout(state)

    def forward(self, query_x, program):
        check_observations(query_x, self.config, 2)
        validate_program(program, self.config, query_x.shape[0])
        if self.config.hard_grounding and self.training:
            raise ValueError("Hard grounding is evaluation-only")
        initial = self.encode(query_x)
        state = initial
        for step in range(program.values.shape[1]):
            candidate = self.advance(state, initial, program.values[:, step])
            active = program.mask[:, step, None, None]
            state = torch.where(active, candidate, state)
            # Ground only between active transitions; decode the executed endpoint.
            if self.config.hard_grounding and step + 1 < program.values.shape[1]:
                with torch.no_grad():
                    cleaned = self.encode(self.decode(state).argmax(-1))
                continues = program.mask[:, step + 1, None, None]
                state = torch.where(continues, cleaned, state)
        return self.decode(state)


class CategoricalConsumer(Consumer):
    """Paper-shaped NLI executor; every recurrent state is an output distribution."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Parameter(torch.randn(config.observation_vocab, config.width) * 0.02)
        self.positions = Positions(config.width, config.max_observation_length)
        self.control = ControlEmbedding(config)
        self.transition = nn.ModuleList(
            Block(config, cross=True) for _ in range(config.executor_layers)
        )
        self.readout = nn.Linear(config.width, config.observation_vocab)

    def forward(self, query_x, program):
        check_observations(query_x, self.config, 2)
        validate_program(program, self.config, query_x.shape[0])
        state = F.one_hot(query_x, self.config.observation_vocab).to(self.embedding)
        for step in range(program.values.shape[1]):
            hidden = self.positions(state @ self.embedding)
            control = self.control(program.values[:, step])[:, None, :]
            for layer in self.transition:
                hidden = layer(hidden, memory=control)
            logits = self.readout(hidden)
            if self.config.categorical_state == "hard":
                candidate = straight_through(logits, self.config.temperature)
            elif self.config.sample_relaxed and self.training:
                candidate = F.gumbel_softmax(
                    logits, tau=self.config.temperature, hard=False, dim=-1
                )
            else:
                candidate = (logits / self.config.temperature).softmax(-1)
            skip = self.control.skip_probability(program.values[:, step])[:, None, None]
            updated = skip * state + (1 - skip) * candidate
            state = torch.where(program.mask[:, step, None, None], updated, state)
        return state.clamp_min(1e-9).log()


class WholeCodeConsumer(Consumer):
    """Joint cross-attention to all ordered code slots, with one decoding pass."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = ObservationEncoder(config)
        self.control = ControlEmbedding(config)
        self.code_positions = Positions(config.width, config.program_length)
        self.layers = nn.ModuleList(
            Block(config, cross=True) for _ in range(config.executor_layers)
        )
        self.readout = nn.Linear(config.width, config.observation_vocab)

    def forward(self, query_x, program):
        check_observations(query_x, self.config, 2)
        validate_program(program, self.config, query_x.shape[0])
        state = self.encoder(query_x)
        code = self.code_positions(self.control(program.values))
        for layer in self.layers:
            state = layer(state, memory=code, memory_padding=~program.mask)
        return self.readout(state)
