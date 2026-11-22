"""Recur on abstract state, then read bytes from the selected state."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.brainfuck_nli.model import NeuralInterpreter
from language_regularisation.models.symbolic.shared.attention import Positions

EOS = 256
BOS = 257


def decoder_examples(encoded):
    lengths = encoded.ne(0).sum(1)
    size = int(lengths.max()) + 1
    positions = torch.arange(size, device=encoded.device)
    raw = F.pad(encoded - 1, (0, 1))[:, :size]
    targets = torch.where(positions == lengths[:, None], EOS, raw)
    targets = targets.masked_fill(positions > lengths[:, None], -100)
    inputs = F.pad(targets[:, :-1].clamp_min(0), (1, 0), value=BOS)
    return inputs, targets, lengths + 1


def capped_loss(errors, logits, cost):
    """Cost a forced final readout for training; track voluntary halts in evaluation."""
    log_survival = F.pad(F.logsigmoid(-logits[:, :-1]).cumsum(1), (1, 0))
    survival = log_survival.exp()
    weights = survival * F.pad(logits[:, :-1].sigmoid(), (0, 1), value=1)
    nll = (weights * errors).sum(1)
    steps = survival.sum(1)
    return (nll + cost * steps).mean(), nll, steps


class HaltedInterpreter(NeuralInterpreter):
    def __init__(self, recipe):
        if recipe.get("emission_unit") != "byte":
            raise ValueError("Terminal readout expects byte targets")
        super().__init__(recipe, streaming=False)
        spec = self.generator.config
        self.output_limit = recipe["output_limit"]
        self.embedding = nn.Embedding(BOS + 1, spec.width)
        self.output_positions = Positions(spec.width, self.output_limit + 1)
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(
                spec.width,
                spec.heads,
                spec.feedforward,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
            for _ in range(2)
        )
        self.head = nn.Linear(spec.width, EOS + 1)
        self.register_buffer(
            "causal",
            torch.ones(self.output_limit + 1, self.output_limit + 1, dtype=torch.bool).triu(1),
            persistent=False,
        )

    def decode(self, state, prefix):
        x = self.output_positions(self.embedding(prefix))
        n = x.shape[1]
        for layer in self.layers:
            x = layer(x, state, tgt_mask=self.causal[:n, :n], tgt_is_causal=True)
        return self.head(x)

    def forward(self, x, y, cost):
        state, memory = self.initial_state(x, y)
        prefix, targets, sizes = decoder_examples(y.flatten(0, 1))
        losses, halts = [], []
        for _ in range(self.horizon):
            state = self.advance(state, memory)
            halts.append(self.halt(state.mean(1)).squeeze(-1))
            logits = self.decode(state, prefix)
            ce = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
            losses.append(ce.sum(1) / sizes)
        return capped_loss(torch.stack(losses, 1), torch.stack(halts, 1), cost)

    @torch.no_grad()
    def predict(self, x, y):
        state, memory = self.initial_state(x, y, hard=True)
        active = torch.arange(len(state), device=state.device)
        selected = torch.empty_like(state)
        halt_steps = torch.zeros_like(active)
        for step in range(1, self.horizon + 1):
            state = self.advance(state, memory)
            halt = self.halt(state.mean(1)).squeeze(-1) >= 0
            selected[active[halt]] = state[halt]
            halt_steps[active[halt]] = step
            active, state, memory = active[~halt], state[~halt], memory[~halt]
            if active.numel() == 0:
                break
        finished = halt_steps.nonzero().flatten()
        predictions = [[] for _ in range(len(selected))]
        eos_flags = [False] * len(selected)
        if finished.numel():
            memory = selected[finished]
            prefix = torch.full_like(finished[:, None], BOS)
            for pos in range(self.output_limit + 1):
                token = self.decode(memory, prefix)[:, -1].argmax(-1)
                for row, value in zip(finished.tolist(), token.tolist()):
                    if value == EOS:
                        eos_flags[row] = True
                    elif pos < self.output_limit:
                        predictions[row].append(value)
                keep = token != EOS
                finished, memory = finished[keep], memory[keep]
                if finished.numel() == 0:
                    break
                prefix = torch.cat((prefix[keep], token[keep, None]), dim=1)
        return predictions, halt_steps.tolist(), eos_flags
