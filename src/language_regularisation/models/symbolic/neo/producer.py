"""Interleaved support induction with a wholly producer-owned reference system.

The primary typed-workspace adaptation uses a categorical head. An explicitly
selected original-objective control uses normalised VQ. The full reference is frozen
when exporting symbols for independently initialised replacement executors.
"""

from dataclasses import replace

import torch
from torch import nn

from language_regularisation.common.interfaces import Program

from ..shared.channel import channel_values
from ..shared.consumers import WorkspaceConsumer
from ..shared.producer import ExportableProducer, PairStateEncoder
from .quantizer import NormalisedVQControl
from .selection import per_example_nll, select_candidates, select_lengths


class NEOProducer(ExportableProducer):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.reference = WorkspaceConsumer(replace(config, consumer_mode="workspace"))
        self.programmer = PairStateEncoder(config, 1)
        if config.neo_quantizer == "normalized_vq":
            self.reference.control = NormalisedVQControl(config)
            self.head = nn.Linear(config.width, config.width)
        else:
            self.head = nn.Linear(config.width, config.channel_width)

    def _induce_one(self, source, target):
        if self.config.hard_grounding and self.training:
            raise ValueError("Hard grounding is evaluation-only")
        initial = self.reference.encode(source)
        goal = self.reference.encode(target)
        state = initial
        actions, probabilities, losses, exact, grounding = [], [], [], [], []
        quantizer_terms = {key: [] for key in ("commitment", "codebook", "quantizer")}
        for _ in range(self.config.program_length):
            current = state.detach() if self.config.detach_reference_state else state
            hidden = self.programmer(current, goal)[:, 0]
            embedded_control = None
            if self.config.neo_quantizer == "normalized_vq":
                action, embedded_control, diagnostic = self.reference.control.quantise(
                    self.head(hidden), training=self.training
                )
                for key, terms in quantizer_terms.items():
                    terms.append(diagnostic[key])
            else:
                action, diagnostic = channel_values(
                    self.head(hidden), self.config, training=self.training
                )
            actions.append(action)
            if "probabilities" in diagnostic:
                probabilities.append(diagnostic["probabilities"])
            state = self.reference.advance(
                state, initial, action, embedded_control=embedded_control
            )
            logits = self.reference.decode(state)
            losses.append(per_example_nll(logits, target, self.config.pad_id))
            decoded = logits.detach().argmax(-1)
            exact.append((decoded.eq(target) | target.eq(self.config.pad_id)).all(-1))
            # Typed decode/encode agreement is an adaptation of source grounding.
            with torch.no_grad():
                cleaned = self.reference.encode(decoded)
            grounding.append((state - cleaned).square().mean(dim=(1, 2)))
            if self.config.hard_grounding:
                state = cleaned
        loss_by_length = torch.stack(losses, 1)
        lengths = select_lengths(loss_by_length, torch.stack(exact, 1), self.config.length_penalty)
        mask = (
            torch.arange(self.config.program_length, device=source.device)[None, :]
            < lengths[:, None]
        )
        selected = loss_by_length.gather(1, lengths[:, None] - 1).squeeze(1)
        diagnostic = {
            "support_reconstruction": selected,
            "grounding": (torch.stack(grounding, 1) * mask).sum(1) / lengths,
            "selected_lengths": lengths,
        }
        for key, terms in quantizer_terms.items():
            if terms:
                # The official selected terminal step supplies the VQ objective.
                diagnostic[key] = torch.stack(terms, 1).gather(1, lengths[:, None] - 1).squeeze(1)
        if probabilities:
            diagnostic["probabilities"] = torch.stack(probabilities, 1)
        return Program(torch.stack(actions, 1), mask, self.config.channel, diagnostic)

    def forward(self, support_x, support_y):
        self.validate_support(support_x, support_y)
        candidates = [
            self._induce_one(support_x[:, i], support_y[:, i]) for i in range(support_x.shape[1])
        ]
        batch, supports, length = support_x.shape
        if supports == 1:
            chosen = candidates[0]
            chosen.diagnostics["candidate_count"] = torch.tensor(1, device=support_x.device)
            chosen.diagnostics["candidate_support_scores"] = chosen.diagnostics[
                "support_reconstruction"
            ][:, None]
            chosen.diagnostics["selected_support_index"] = torch.zeros(
                batch, dtype=torch.long, device=support_x.device
            )
            chosen.diagnostics["reference_transition_calls"] = torch.tensor(
                self.config.program_length, device=support_x.device
            )
            return chosen
        scores = []
        for candidate in candidates:
            expanded = Program(
                candidate.values.repeat_interleave(supports, 0),
                candidate.mask.repeat_interleave(supports, 0),
                candidate.channel,
            )
            logits = self.reference(support_x.reshape(-1, length), expanded)
            losses = per_example_nll(logits, support_y.reshape(-1, length), self.config.pad_id)
            scores.append(losses.reshape(batch, supports).mean(1))
        score_matrix = torch.stack(scores, 1)
        lengths = torch.stack([p.mask.sum(1) for p in candidates], 1)
        indices = select_candidates(score_matrix.detach(), lengths)
        rows = torch.arange(batch, device=support_x.device)
        values = torch.stack([p.values for p in candidates], 1)[rows, indices]
        mask = torch.stack([p.mask for p in candidates], 1)[rows, indices]
        diagnostic = {
            key: torch.stack([p.diagnostics[key] for p in candidates], 1)[rows, indices]
            for key in candidates[0].diagnostics
        }
        diagnostic.update(
            candidate_count=torch.tensor(supports, device=values.device),
            candidate_support_scores=score_matrix,
            selected_support_index=indices,
            reference_transition_calls=torch.tensor(
                supports * (1 + supports) * self.config.program_length, device=values.device
            ),
        )
        return Program(values, mask, self.config.channel, diagnostic)

    def auxiliary_loss(self, program, *, objective="task_only"):
        if self.config.neo_quantizer == "normalized_vq" and objective != "ungrouped_reconstruction":
            raise ValueError("The VQ variant is restricted to the original-objective control")
        if objective == "task_only":
            return program.values.new_zeros(())
        if objective == "grouped_with_grounding":
            return self.config.grounding_weight * program.diagnostics["grounding"].mean()
        if objective == "ungrouped_reconstruction":
            vq = program.diagnostics.get("quantizer", program.values.new_zeros(()))
            return (
                program.diagnostics["support_reconstruction"].mean()
                + vq.mean()
                + (self.config.grounding_weight * program.diagnostics["grounding"].mean())
            )
        raise ValueError(f"Unknown objective {objective!r}")
