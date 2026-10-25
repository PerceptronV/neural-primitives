"""Reset diagnostics must run at fixed ages and never update the producer."""

import pytest
import torch
from test_acquisition_contract import TinyConsumer, TinyProducer, records

from language_regularisation.training.core import SymbolicAdapter, TrainConfig
from language_regularisation.training.regimes import acquisition_training, ordinary_training


def test_reset_snapshots_and_fixed_probe_diagnostics():
    calls = []

    def snapshot(update, producer):
        calls.append(update)
        assert not producer.training
        return {"costs": {"flops": 7, "elapsed_seconds": 0.1}, "query_score": 0.25}

    _, result = ordinary_training(
        TinyProducer(),
        TinyConsumer(),
        TinyConsumer,
        SymbolicAdapter(strict=False),
        records(),
        records("train_outer_query"),
        records("val_id"),
        TrainConfig(updates=4, batch_size=2, checkpoints=(1, 2, 4)),
        regime="reset",
        reset_period=1,
        selection_interval=1,
        probe=records("val_id").batch(slice(None)),
        probe_task_ids=("a", "b", "a", "b"),
        snapshot_interval=2,
        snapshot_callback=snapshot,
    )
    assert calls == [0, 2, 4]
    reset = [row for row in result["trace"] if row["event"] == "reset"]
    assert len(reset) == 3
    assert all(row["before_reset"]["code_ids"] == row["after_reset"]["code_ids"] for row in reset)
    assert all(row["after_reset"]["drift"]["aligned_token_change"] == 0 for row in reset)
    validation = [row for row in result["trace"] if row["event"] == "validation"]
    assert all(row["consumer_age"] == 1 for row in validation)
    assert all("codes_shared_by_distinct_tasks" in row["probe"]["collisions"] for row in validation)
    assert result["costs"]["diagnostic_acquisition_flops"] == 21
    assert result["selection"].startswith("resident ID")


def test_snapshot_callback_cannot_mutate_frozen_producer():
    def invalid(_update, producer):
        with torch.no_grad():
            producer.weight.add_(1)
        return {}

    with pytest.raises(RuntimeError, match="Producer values"):
        ordinary_training(
            TinyProducer(),
            TinyConsumer(),
            TinyConsumer,
            SymbolicAdapter(strict=False),
            records(),
            records("train_outer_query"),
            records("val_id"),
            TrainConfig(updates=2, batch_size=2, checkpoints=(1, 2)),
            regime="reset",
            reset_period=1,
            selection_interval=1,
            snapshot_interval=1,
            snapshot_callback=invalid,
        )


def test_snapshot_interval_must_match_fixed_consumer_age():
    with pytest.raises(ValueError, match="multiple"):
        ordinary_training(
            TinyProducer(),
            TinyConsumer(),
            TinyConsumer,
            SymbolicAdapter(strict=False),
            records(),
            records("train_outer_query"),
            records("val_id"),
            TrainConfig(updates=4, batch_size=2, checkpoints=(2, 4)),
            regime="reset",
            reset_period=2,
            selection_interval=2,
            snapshot_interval=3,
            snapshot_callback=lambda *_args: {},
        )


def test_acquisition_selection_compute_is_included_once():
    logs = acquisition_training(
        TinyProducer(),
        TinyConsumer,
        SymbolicAdapter(strict=False),
        records(),
        records("train_outer_query"),
        TrainConfig(updates=1, batch_size=2, checkpoints=(1,)),
        iterations=1,
        learners=2,
        outer_query_records=2,
        callback=lambda *_args: {"costs": {"flops": 17, "elapsed_seconds": 0.25}},
    )
    row = logs[0]
    assert row["flops_include_outer_backward"]
    assert (
        row["flops_total_training"]
        == row["flops_before_outer_backward"] + row["flops_outer_optimiser"] + 17
    )
    assert row["selection_diagnostics"]["costs"]["elapsed_seconds"] == 0.25


def test_progress_observation_preserves_updates_and_selection():
    calls = []

    def observe(update, loss):
        assert not loss.requires_grad
        calls.append((update, float(loss)))

    results = []
    for callback in (None, observe):
        torch.manual_seed(481)
        producer = TinyProducer()
        consumer, result = ordinary_training(
            producer,
            TinyConsumer(),
            TinyConsumer,
            SymbolicAdapter(strict=False),
            records(),
            records("train_outer_query"),
            records("val_id"),
            TrainConfig(updates=4, batch_size=2, checkpoints=(1, 2, 4)),
            selection_interval=2,
            progress_callback=callback,
        )
        results.append((producer.state_dict(), consumer.state_dict(), result))
    assert [step for step, _ in calls] == [1, 2, 3, 4]
    for a, b in zip(results[0][:2], results[1][:2]):
        assert all(torch.equal(a[key], b[key]) for key in a)
    assert results[0][2]["selected_update"] == results[1][2]["selected_update"]
    assert results[0][2]["selected_metrics"] == results[1][2]["selected_metrics"]


def test_resets_preserve_producer_adam_moments_and_restart_consumer_adam(monkeypatch):
    producer = TinyProducer()
    original_adam = torch.optim.Adam
    steps = []
    previous_moment = []

    class ObservedAdam(original_adam):
        def step(self, closure=None):
            state = self.state.get(producer.weight, {})
            if previous_moment:
                assert torch.equal(state["exp_avg"], previous_moment[-1])
            result = super().step(closure)
            consumer = next(
                p for g in self.param_groups for p in g["params"] if p is not producer.weight
            )
            steps.append(
                (int(self.state[producer.weight]["step"]), int(self.state[consumer]["step"]))
            )
            previous_moment.append(self.state[producer.weight]["exp_avg"].clone())
            return result

    monkeypatch.setattr(torch.optim, "Adam", ObservedAdam)
    ordinary_training(
        producer,
        TinyConsumer(),
        TinyConsumer,
        SymbolicAdapter(strict=False),
        records(),
        records("train_outer_query"),
        records("val_id"),
        TrainConfig(updates=6, batch_size=2, checkpoints=(2, 4, 6)),
        regime="reset",
        reset_period=2,
        selection_interval=2,
    )
    assert steps == [(1, 1), (2, 2), (3, 1), (4, 2), (5, 1), (6, 2)]
