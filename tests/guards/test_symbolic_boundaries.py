"""I1, I3, I4, I5 and I11, including deliberate violations."""

import inspect

import pytest
import torch

from language_regularisation.common.interfaces import Program
from language_regularisation.models.symbolic import SymbolicConfig, make_consumer, make_producer
from language_regularisation.models.symbolic.guards import (
    assert_independent,
    assert_unchanged,
    state_snapshot,
)


def config(**kwargs):
    return SymbolicConfig(
        observation_vocab=11,
        max_observation_length=4,
        width=8,
        heads=2,
        feedforward=16,
        encoder_layers=1,
        executor_layers=1,
        alphabet_size=4,
        program_length=2,
        **kwargs,
    )


@pytest.mark.parametrize("architecture", ["nli", "neo"])
def test_support_only_api_and_hard_export(architecture):
    producer = make_producer(architecture, config()).eval()
    assert list(inspect.signature(producer.forward).parameters) == ["support_x", "support_y"]
    x = torch.tensor([[[1, 2, 3, 0]]])
    y = torch.tensor([[[3, 2, 1, 0]]])
    before = state_snapshot(producer)
    first = producer(x, y)
    second = producer(x, y)
    torch.testing.assert_close(first.values, second.values)
    first.validate()
    assert_unchanged(producer, before)
    exported = producer.export(x, y)
    assert not exported.values.requires_grad and exported.diagnostics == {}
    assert exported.mask.sum() >= 1
    # A probability/confidence side channel deliberately violates I3.
    with pytest.raises(ValueError, match="side channel"):
        Program(torch.full_like(first.values, 0.25), first.mask).validate()


def test_new_consumer_is_independent_and_alias_is_detected():
    producer = make_producer("neo", config())
    consumer = make_consumer(config())
    assert_independent(producer, consumer)
    with pytest.raises(ValueError, match="shared"):
        assert_independent(producer, producer.reference)
    before = state_snapshot(producer)
    with torch.no_grad():
        next(producer.parameters()).add_(1)
    with pytest.raises(ValueError, match="mutated"):
        assert_unchanged(producer, before)


def test_invalid_program_shape_and_prefix_rejected():
    consumer = make_consumer(config())
    x = torch.tensor([[1, 2, 3, 0]])
    values = torch.nn.functional.one_hot(torch.tensor([[1, 2]]), 4).float()
    with pytest.raises(ValueError, match="prefix"):
        consumer(x, Program(values, torch.tensor([[False, True]])))
    with pytest.raises(ValueError, match="width"):
        consumer(x, Program(values[..., :3], torch.tensor([[True, True]])))


def test_secondary_relaxed_execution_is_explicitly_labelled():
    consumer = make_consumer(config())
    x = torch.tensor([[1, 2, 3, 0]])
    values = torch.full((1, 2, 4), 0.25)
    mask = torch.ones((1, 2), dtype=torch.bool)
    assert torch.isfinite(consumer(x, Program(values, mask, "relaxed"))).all()
    with pytest.raises(ValueError, match="side channel"):
        consumer(x, Program(values, mask, "discrete"))
    with pytest.raises(ValueError, match="channel"):
        consumer(x, Program(values, mask, "continuous"))


def test_primary_adapter_rejects_relaxed_relabelling_of_hard_condition():
    from language_regularisation.training.core import SymbolicAdapter

    class Mislabelled(torch.nn.Module):
        config = type("Declared", (), {"channel": "discrete"})()

        def forward(self, x, y):
            return Program(
                torch.full((len(x), 2, 4), 0.25), torch.ones(len(x), 2, dtype=torch.bool), "relaxed"
            )

    with pytest.raises(ValueError, match="registered condition"):
        SymbolicAdapter().produce(
            Mislabelled(),
            {
                "support_x": torch.ones(1, 1, 4, dtype=torch.long),
                "support_y": torch.ones(1, 1, 4, dtype=torch.long),
            },
        )
