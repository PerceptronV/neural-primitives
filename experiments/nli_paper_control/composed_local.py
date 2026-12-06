"""Local categorical NLI with the three-change generator/interpreter configuration."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.nli_paper_control.model import NormalisedNLIProducer
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.models.symbolic.shared.attention import Positions
from language_regularisation.models.symbolic.shared.consumers import CategoricalConsumer


class LocalCompositionNLI(nn.Module):
    """Raw list values enter at 0..V-1; the local interpreter also models padding."""

    def __init__(
        self, *, seq_len, alphabet_size, program_len, vocab_size, d_model, n_heads,
        d_ff, n_encoder_layers, n_decoder_layers, pos_enc="sine",
    ):
        super().__init__()
        if pos_enc != "sine":
            raise ValueError("The selected generator uses sinusoidal positions")
        config = SymbolicConfig(
            observation_vocab=alphabet_size + 1, pad_id=0, max_observation_length=seq_len,
            alphabet_size=vocab_size, program_length=program_len, width=d_model, heads=n_heads,
            feedforward=d_ff, encoder_layers=n_encoder_layers, executor_layers=n_decoder_layers,
            consumer_mode="categorical", categorical_state="soft", channel="relaxed",
            sample_relaxed=True,
        )
        # Construct in the same order as the ablation so that all local initial
        # weights can be reproduced from the same seed at the compact dimensions.
        self.producer = NormalisedNLIProducer(config)
        self.consumer = CategoricalConsumer(config)
        for block in self.consumer.transition:
            block.cross = block.cross_norm = None
        self.producer.score_norm = nn.LayerNorm(d_model)
        enc = self.producer.pair_encoder
        enc.types = None
        enc.positions = Positions(d_model, program_len + 2 * seq_len)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout=0., activation="relu", batch_first=True,
            norm_first=True,
        )
        enc.encoder = layer if n_encoder_layers == 1 else nn.TransformerEncoder(
            layer, n_encoder_layers, enable_nested_tensor=False,
        )

    def encode(self, sx, sy, tau_e=None):
        batch, supports, _ = sx.shape
        g = self.producer
        enc = g.pair_encoder
        slots = enc.slots.expand(batch * supports, -1, -1)
        source = g.embedding(sx.flatten(0, 1) + 1)
        target = g.embedding(sy.flatten(0, 1) + 1)
        sequence = enc.positions(torch.cat((slots, source, target), dim=1))
        hidden = enc.encoder(sequence)[:, :slots.shape[1]]
        means = hidden.reshape(batch, supports, slots.shape[1], -1).mean(1)
        with torch.autocast(device_type=means.device.type, enabled=False):
            logits = g.head(g.score_norm(means.float()))
        program = logits.softmax(-1) if tau_e is None else F.gumbel_softmax(logits, tau=tau_e)
        return program, logits

    def interpret(self, x, program, tau_d=None):
        d = self.consumer
        state = F.one_hot(x + 1, d.config.observation_vocab).to(d.embedding)
        controls = d.control(program)
        for step in range(program.shape[1]):
            hidden = d.positions(state @ d.embedding) + controls[:, step, None]
            for block in d.transition:
                hidden = block(hidden)
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                logits = d.readout(hidden.float())
            candidate = logits.softmax(-1) if tau_d is None else F.gumbel_softmax(logits, tau=tau_d)
            skip = program[:, step, 0, None, None]
            state = skip * state + (1 - skip) * candidate
        # Native local evaluation and NLL use log(clamp(state, 1e-9))[...,1:].
        # Preserve the full recurrent state, including padding, until this output.
        return state[..., 1:].clamp_min(1e-9)

    def forward(self, sx, sy, qx, tau_e, tau_d):
        program, logits = self.encode(sx, sy, tau_e)
        return self.interpret(qx, program, tau_d), program, logits
