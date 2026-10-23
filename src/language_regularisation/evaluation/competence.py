"""Prerequisites prevent co-adaptation or code-independent prediction being called acquisition."""

from __future__ import annotations

import torch

from language_regularisation.analysis.interventions import remove_code
from language_regularisation.common.provenance import frozen_values
from language_regularisation.training.acquisition import evaluate


class CodeRemovedProducer(torch.nn.Module):
    def __init__(self, producer):
        super().__init__()
        self.producer = producer

    def forward(self, *args):
        return remove_code(self.producer(*args))


def symbolic_gate(
    producer,
    consumer,
    adapter,
    validation,
    *,
    batch_size=64,
    device="cpu",
    minimum_accuracy=0.8,
    minimum_code_gap=0.1,
):
    if validation.partition != "val_id":
        raise ValueError("Feasibility selection uses ID validation only")
    with frozen_values(producer, detach=True):
        resident = evaluate(producer, consumer, adapter, validation, batch_size, device)
        removed = evaluate(
            CodeRemovedProducer(producer), consumer, adapter, validation, batch_size, device
        )
    gap = resident["exact_accuracy"] - removed["exact_accuracy"]
    return {
        "passed": resident["exact_accuracy"] >= minimum_accuracy and gap >= minimum_code_gap,
        "resident": resident,
        "code_removed": removed,
        "code_gap": gap,
        "minimum_accuracy": minimum_accuracy,
        "minimum_code_gap": minimum_code_gap,
        "interpretation": "Task feasibility and code dependence, not evidence for faster acquisition",
    }
