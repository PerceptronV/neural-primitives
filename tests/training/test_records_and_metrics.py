"""Typed exactness, lazy data concatenation and training-boundary rejection."""

import pytest
import torch
from test_meta_dependency import InnerOnlyProducer, RegressionAdapter, ScalarConsumer, corpus

from language_regularisation.data.serialization import TypedSerializer
from language_regularisation.training.acquisition import acquire
from language_regularisation.training.core import (
    TrainConfig,
    concatenate_records,
    symbolic_exact_matches,
)
from language_regularisation.training.functional import clip_gradients
from language_regularisation.training.meta import meta_objective


def test_eos_stopping_and_typed_exactness():
    codec = TypedSerializer(max_length=8)
    target = torch.tensor([codec.encode_output(3), codec.encode_output((3,))])
    prediction = target.clone()
    prediction[0, 4:] = 70  # Parallel outputs after EOS are never emitted.
    assert symbolic_exact_matches(prediction, target).tolist() == [True, True]
    prediction[1] = target[0]  # A scalar is not a one-element list.
    assert symbolic_exact_matches(prediction, target).tolist() == [True, False]
    prediction[0, 0] = codec.ARG  # Malformed prefix.
    assert symbolic_exact_matches(prediction, target).tolist() == [False, False]
    prediction = torch.full_like(target, 10)  # No EOS.
    assert not symbolic_exact_matches(prediction, target).any()


def test_lazy_concat_keeps_requested_order_and_never_reads_all_rows():
    class Lazy:
        def __init__(self, offset, partition):
            self.record_ids = tuple(str(offset + i) for i in range(4))
            self.task_ids = ("a", "b", "a", "b")
            self.partition, self.calls, self.offset = partition, [], offset

        def __len__(self):
            return 4

        def batch(self, ids, device="cpu"):
            ids = torch.as_tensor(ids)
            self.calls.append(ids.tolist())
            return {"value": (ids + self.offset).to(device)[:, None]}

    a, b = Lazy(0, "train_fit"), Lazy(10, "train_outer_query")
    combined = concatenate_records(a, b)
    combined.assert_inner()
    assert combined.batch([6, 1, 5])["value"].flatten().tolist() == [12, 1, 11]
    assert a.calls == [[1]] and b.calls == [[2, 1]]
    assert combined.subset([6, 1, 5]).batch([2, 0])["value"].flatten().tolist() == [11, 12]
    with pytest.raises(ValueError, match="Duplicate"):
        concatenate_records(a, a)


def test_extra_query_cannot_be_training_records():
    with pytest.raises(ValueError, match="extra query partition"):
        acquire(
            InnerOnlyProducer(),
            ScalarConsumer,
            RegressionAdapter(),
            corpus("train_fit"),
            corpus("val_id"),
            TrainConfig(updates=1, checkpoints=(1,)),
            seed=7,
            extra_queries={"oops": corpus("train_fit")},
        )


def test_meta_rejects_parameter_alias_and_eval_only_buffer_mutation():
    class AliasedConsumer(ScalarConsumer):
        def __init__(self, producer):
            super().__init__()
            self.weight = producer.theta

    producer = InnerOnlyProducer()
    settings = TrainConfig(updates=1, checkpoints=(0, 1), batch_size=2)
    with pytest.raises(ValueError, match="aliases"):
        meta_objective(
            producer,
            lambda: AliasedConsumer(producer),
            RegressionAdapter(),
            corpus("train_fit"),
            corpus("train_outer_query"),
            settings,
            seeds=(3, 4),
        )

    class MutatingConsumer(ScalarConsumer):
        def __init__(self):
            super().__init__()
            self.register_buffer("counter", torch.zeros(()))

        def forward(self, x, program):
            if not self.training:
                self.counter.add_(1)
            return super().forward(x, program)

    with pytest.raises(RuntimeError, match="Query evaluation mutated"):
        meta_objective(
            InnerOnlyProducer(),
            MutatingConsumer,
            RegressionAdapter(),
            corpus("train_fit"),
            corpus("train_outer_query"),
            settings,
            seeds=(3, 4),
        )


def test_gradient_clipping_has_finite_second_derivative_with_unused_parameter():
    outer = torch.tensor(0.4, requires_grad=True)
    gradients = {"used": outer.square().reshape(1), "unused": (outer * 0).reshape(1)}
    clipped = clip_gradients(gradients, 0.1)
    (first,) = torch.autograd.grad(clipped["used"].sum(), outer, create_graph=True)
    (second,) = torch.autograd.grad(first, outer)
    assert torch.isfinite(first) and torch.isfinite(second)


def test_distinct_labels_are_not_inflated_by_repeated_specifications():
    fit = corpus("train_fit")
    fit.example_ids = ("meaning-a:x0", "meaning-b:x0", "meaning-a:x0", "meaning-b:x0")
    assert fit.subset([2, 0]).example_ids == ("meaning-a:x0", "meaning-a:x0")
    query = corpus("val_id")
    combined = concatenate_records(fit, query)
    assert combined.example_ids[:4] == fit.example_ids
    result = acquire(
        InnerOnlyProducer(),
        ScalarConsumer,
        RegressionAdapter(),
        fit,
        query,
        TrainConfig(updates=1, batch_size=4, checkpoints=(1,)),
        seed=7,
    )
    assert result.costs["distinct_examples"] == 2
    assert result.costs["examples_seen"] == 4
