"""I6: isolate the producer's influence through learning and finite-difference it."""

import pytest
import torch
from torch import nn

from language_regularisation.common.interfaces import Program
from language_regularisation.training.core import TaskAdapter, TensorRecords, TrainConfig
from language_regularisation.training.meta import meta_objective


class InnerOnlyProducer(nn.Module):
    def __init__(self, value=0.7):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor(value, dtype=torch.float64))

    def forward(self, support_x, support_y):
        del support_y
        # Final/outer task evidence is constant. There is deliberately no direct
        # producer graph in query execution; only inner examples use theta.
        if torch.count_nonzero(support_x) == 0:
            values = torch.ones_like(support_x)
        else:
            values = self.theta * support_x
        return Program(values, torch.ones(values.shape[:2], dtype=torch.bool), "continuous")


class ScalarConsumer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(0.4 + 0.1 * torch.randn((), dtype=torch.float64))

    def forward(self, query_x, program):
        del query_x
        return self.weight * program.values[:, 0, 0]


class RegressionAdapter(TaskAdapter):
    def produce(self, producer, batch):
        return producer(batch["support_x"], batch["support_y"])

    def predict(self, consumer, batch, program):
        return consumer(batch["query_x"], program)

    def loss(self, prediction, batch):
        return (prediction - batch["query_y"]).square().mean()

    def metrics(self, prediction, batch):
        return {"loss": float(self.loss(prediction, batch))}


def corpus(partition):
    inner = partition == "train_fit"
    x = torch.tensor([0.5, 1.8, 2.2, 0.9], dtype=torch.float64).reshape(4, 1, 1)
    if not inner:
        x = torch.zeros_like(x)
    y = torch.tensor([1.0, -0.4, 0.2, 1.3] if inner else [0.8, -0.1, 0.4, 0.5], dtype=torch.float64)
    return TensorRecords(
        {"support_x": x, "support_y": x, "query_x": x[:, 0], "query_y": y},
        tuple(f"{partition}:{i}" for i in range(4)),
        ("a", "b", "a", "b"),
        partition,
    )


@pytest.mark.parametrize("optimiser", ["sgd", "adam"])
def test_meta_derivative_only_through_inner_learning_matches_finite_difference(optimiser):
    adapter = RegressionAdapter()
    fit, query = corpus("train_fit"), corpus("train_outer_query")
    config = TrainConfig(
        updates=3,
        batch_size=2,
        checkpoints=(1, 3),
        learning_rate=0.07,
        gradient_clip=0.0,
        optimiser=optimiser,
    )
    producer = InnerOnlyProducer()
    query_program = adapter.produce(producer, query.tensors)
    assert not query_program.values.requires_grad
    objective, _ = meta_objective(
        producer, ScalarConsumer, adapter, fit, query, config, seeds=(3, 5), order_seed=17
    )
    (gradient,) = torch.autograd.grad(objective, producer.theta)
    step = 1e-5

    def value(theta):
        model = InnerOnlyProducer(theta)
        result, _ = meta_objective(
            model, ScalarConsumer, adapter, fit, query, config, seeds=(3, 5), order_seed=17
        )
        return float(result.detach())

    numerical = (value(0.7 + step) - value(0.7 - step)) / (2 * step)
    assert abs(numerical) > 1e-7, "Toy must expose a nonzero through-learning effect"
    torch.testing.assert_close(
        gradient, torch.tensor(numerical, dtype=torch.float64), rtol=2e-5, atol=2e-7
    )


def test_deliberately_detached_inner_update_loses_only_producer_path():
    producer, consumer, adapter = InnerOnlyProducer(), ScalarConsumer(), RegressionAdapter()
    fit, query = corpus("train_fit").tensors, corpus("train_outer_query").tensors
    loss = adapter.loss(consumer(fit["query_x"], adapter.produce(producer, fit)), fit)
    (update,) = torch.autograd.grad(loss, consumer.weight, create_graph=False)
    adapted = consumer.weight - 0.07 * update  # Deliberate first-order break.
    result = adapted * adapter.produce(producer, query).values[:, 0, 0]
    (gradient,) = torch.autograd.grad(
        adapter.loss(result, query), producer.theta, allow_unused=True
    )
    assert gradient is None


@pytest.mark.parametrize("optimiser", ["sgd", "adam"])
def test_recomputed_sequential_replica_gradients_equal_full_graph(optimiser):
    from dataclasses import replace

    producer = InnerOnlyProducer()
    fit, query = corpus("train_fit"), corpus("train_outer_query")
    config = TrainConfig(
        updates=3,
        batch_size=2,
        checkpoints=(0, 1, 3),
        learning_rate=0.07,
        gradient_clip=0,
        optimiser=optimiser,
        checkpoint_activations=False,
    )
    objective, _ = meta_objective(
        producer,
        ScalarConsumer,
        RegressionAdapter(),
        fit,
        query,
        config,
        seeds=(3, 5),
        order_seed=17,
    )
    (expected,) = torch.autograd.grad(objective, producer.theta)
    actual, log = meta_objective(
        producer,
        ScalarConsumer,
        RegressionAdapter(),
        fit,
        query,
        replace(config, checkpoint_activations=True),
        seeds=(3, 5),
        order_seed=17,
        backward=True,
    )
    assert not actual.requires_grad
    assert log["flops_include_outer_backward"] and log["replica_gradient_accumulation"]
    torch.testing.assert_close(actual, objective.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(producer.theta.grad, expected, rtol=1e-12, atol=1e-12)


def test_explicit_auxiliary_objective_preserves_task_learning_term():
    class Regularised(RegressionAdapter):
        def auxiliary_loss(self, producer, program):
            return 0.3 * producer.theta.square()

    producer = InnerOnlyProducer()
    fit, query = corpus("train_fit"), corpus("train_outer_query")
    config = TrainConfig(
        updates=2, batch_size=2, checkpoints=(1, 2), optimiser="sgd", learning_rate=0.07
    )
    primary, _ = meta_objective(
        producer, ScalarConsumer, RegressionAdapter(), fit, query, config, seeds=(3, 5)
    )
    auxiliary, _ = meta_objective(
        producer, ScalarConsumer, Regularised(), fit, query, config, seeds=(3, 5)
    )
    torch.testing.assert_close(auxiliary - primary, 0.3 * producer.theta.square())
    (delta,) = torch.autograd.grad(auxiliary - primary, producer.theta)
    torch.testing.assert_close(delta, 0.6 * producer.theta)
