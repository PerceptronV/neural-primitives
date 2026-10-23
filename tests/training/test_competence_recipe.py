"""End-only validation training and exact recovery including prefetched indices."""

import pytest
import torch
from test_acquisition_contract import TinyConsumer, TinyProducer, records

from language_regularisation.experiments.competence import fit_competence, learning_rate_factor
from language_regularisation.training.core import SymbolicAdapter, TrainConfig


def test_warmup_cosine_reaches_declared_endpoints():
    assert learning_rate_factor(0, 10, 2, 0.1) == 0.5
    assert learning_rate_factor(1, 10, 2, 0.1) == 1
    assert learning_rate_factor(2, 10, 2, 0.1) == 1
    assert learning_rate_factor(9, 10, 2, 0.1) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        learning_rate_factor(0, 10, 10, 0.1)


def test_resume_preserves_weights_optimiser_order_rng_and_budget(tmp_path):
    settings = TrainConfig(updates=6, batch_size=3, checkpoints=(1, 6))
    recipe = {"warmup_updates": 2, "checkpoint_interval": 2, "progress_interval": 1}
    binding = {"test": "fixed"}

    def models():
        torch.manual_seed(992)
        return TinyProducer(), TinyConsumer()

    producer, consumer = models()
    full = fit_competence(
        producer,
        consumer,
        SymbolicAdapter(strict=False),
        records(),
        settings,
        recipe,
        tmp_path / "full",
        seed=19,
        binding=binding,
    )
    expected = [p.detach().clone() for m in (producer, consumer) for p in m.parameters()]
    producer, consumer = models()

    def interrupt(update):
        if update == 2:
            raise KeyboardInterrupt()
        return {}

    with pytest.raises(KeyboardInterrupt):
        fit_competence(
            producer,
            consumer,
            SymbolicAdapter(strict=False),
            records(),
            settings,
            recipe,
            tmp_path / "partial",
            seed=19,
            binding=binding,
            checkpoint_builder=interrupt,
        )
    state = torch.load(tmp_path / "partial/training-state.pt", weights_only=False)
    assert state["update"] == 2 and state["pending"] is not None
    producer, consumer = models()
    resumed = fit_competence(
        producer,
        consumer,
        SymbolicAdapter(strict=False),
        records(),
        settings,
        recipe,
        tmp_path / "resumed",
        seed=19,
        binding=binding,
        resume=state,
    )
    actual = [p.detach() for m in (producer, consumer) for p in m.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))
    assert full["examples_seen"] == resumed["examples_seen"] == 18
    assert full["distinct_examples"] == resumed["distinct_examples"]
    assert full["flops"] == resumed["flops"]
    with pytest.raises(ValueError, match="binding"):
        fit_competence(
            producer,
            consumer,
            SymbolicAdapter(strict=False),
            records(),
            settings,
            recipe,
            tmp_path / "wrong",
            seed=19,
            binding={"test": "changed"},
            resume=state,
        )
