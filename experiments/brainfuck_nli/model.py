"""Latent programs, recurrent execution and exact blank-only stream alignment."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.nli_paper_control.model import NormalisedNLIProducer, loo_embeddings
from language_regularisation.models.symbolic.config import SymbolicConfig
from language_regularisation.models.symbolic.shared.attention import Block, Encoder, Positions


def stream_targets(encoded, unit):
    """Convert byte+1 observations into raw stream symbols and true lengths."""
    raw = (encoded - 1).clamp_min(0)
    lengths = encoded.ne(0).sum(1)
    if unit == "byte":
        return raw, lengths
    if unit != "bit":
        raise ValueError(f"Unknown emission unit {unit}")
    shifts = torch.arange(7, -1, -1, device=raw.device)
    return ((raw[..., None] >> shifts) & 1).flatten(1), lengths * 8


def stream_loss(emissions, halts, targets, lengths, step_cost):
    """Inputs are batch × time logits, padded raw symbol targets and actual lengths."""
    log_q = emissions.log_softmax(-1)
    log_h = F.logsigmoid(halts)
    log_continue = F.logsigmoid(-halts)
    # Probability of reaching each step before deciding to halt there.
    survival = F.pad(log_continue.cumsum(1)[:, :-1], (1, 0))
    expected_steps = survival.exp().sum(1)
    # Conditional on executing the steps. Keep only reachable prefix lengths.
    prefix = emissions.new_zeros((len(targets), 1))
    successes = []
    for t in range(emissions.shape[1]):
        old = prefix.shape[1]
        reachable = min(old, targets.shape[1])
        stay = prefix + log_q[:, t, -1:]
        emit = prefix[:, :reachable] + log_q[:, t].gather(1, targets[:, :reachable])
        overlap = min(reachable, old - 1)
        prefix = torch.cat(
            (
                stay[:, :1],
                torch.logaddexp(stay[:, 1 : 1 + overlap], emit[:, :overlap]),
                emit[:, overlap:],
            ),
            dim=1,
        )
        matched = prefix.gather(1, lengths.clamp(max=prefix.shape[1] - 1)[:, None])[:, 0]
        successes.append(
            (survival[:, t] + log_h[:, t] + matched).masked_fill(
                lengths >= prefix.shape[1], -torch.inf
            )
        )
    nll = -torch.stack(successes, 1).logsumexp(1)
    return nll.mean() + step_cost * expected_steps.mean(), nll, expected_steps


class NeuralInterpreter(nn.Module):
    def __init__(self, recipe, *, streaming=True):
        super().__init__()
        spec = SymbolicConfig(**recipe["model"])
        self.generator = NormalisedNLIProducer(spec)
        self.code_embedding = nn.Linear(spec.alphabet_size, spec.width, bias=False)
        self.code_positions = Positions(spec.width, spec.program_length)
        self.code_encoder = Encoder(spec, spec.encoder_layers)
        self.input_embedding = nn.Embedding(257, spec.width)
        self.initial = nn.Parameter(torch.randn(recipe["state_length"], spec.width) * 0.02)
        self.positions = Positions(spec.width, recipe["state_length"])
        self.transition = nn.ModuleList(
            Block(spec, cross=True) for _ in range(spec.executor_layers)
        )
        if streaming:
            self.emit = nn.Linear(
                spec.width, {"bit": 3, "byte": 257}[recipe.get("emission_unit", "byte")]
            )
        self.halt = nn.Linear(spec.width, 1)
        nn.init.zeros_(self.halt.weight)
        nn.init.constant_(self.halt.bias, -math.log(7))
        self.horizon = recipe["steps"]

    def initial_state(self, inputs, outputs, hard=False):
        evidence = loo_embeddings(self.generator, inputs, outputs)
        code = self.generator.from_embeddings(evidence.flatten(0, 1)).values
        if hard:
            code = F.one_hot(code.argmax(-1), code.shape[-1]).to(code)
        memory = self.code_encoder(self.code_positions(self.code_embedding(code)))
        x = F.pad(inputs.flatten(0, 1), (0, len(self.initial) - inputs.shape[-1]))
        state = self.positions(
            torch.where(x[..., None] != 0, self.input_embedding(x), self.initial)
        )
        return state, memory

    def advance(self, state, memory):
        for block in self.transition:
            state = block(state, memory=memory)
        return state

    def forward(self, inputs, outputs, hard=False):
        state, memory = self.initial_state(inputs, outputs, hard)
        emissions, halts = [], []
        for _ in range(self.horizon):
            state = self.advance(state, memory)
            vector = state.mean(1)
            emissions.append(self.emit(vector))
            halts.append(self.halt(vector).squeeze(-1))
        return torch.stack(emissions, 1), torch.stack(halts, 1)
