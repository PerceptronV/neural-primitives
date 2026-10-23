"""Written before the acquisition runner: deliberate violation paths included."""

import pytest
import torch
from torch import nn

from language_regularisation.common.interfaces import Program, straight_through
from language_regularisation.training.acquisition import acquire, fresh_consumer
from language_regularisation.training.core import SymbolicAdapter, TensorRecords, TrainConfig
from language_regularisation.training.functional import differentiable_adam_step
from language_regularisation.training.meta import meta_objective


class TinyProducer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, 2) * 0.1)

    def forward(self, x, y):
        logits = self.weight[x[:, 0, 0] % 2].unsqueeze(1)
        return Program(straight_through(logits), torch.ones(len(x), 1, dtype=torch.bool))


class TinyConsumer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, 3) * 0.1)

    def forward(self, x, p):
        return (p.values[:, 0] @ self.weight)[:, None, :]


def records(partition="train_fit"):
    return TensorRecords(
        {
            "support_x": torch.tensor([[[0]], [[1]], [[0]], [[1]]]),
            "support_y": torch.tensor([[[1]], [[2]], [[1]], [[2]]]),
            "query_x": torch.zeros(4, 1, dtype=torch.long),
            "query_y": torch.tensor([[1], [2], [1], [2]]),
        },
        tuple(f"{partition}:{i}" for i in range(4)),
        ("a", "b", "a", "b"),
        partition,
    )


def test_hard_forward_has_gradient_and_rejects_soft_side_channel():
    x = torch.tensor([[[0.2, 0.8]]], requires_grad=True)
    p = Program(straight_through(x), torch.ones(1, 1, dtype=torch.bool))
    p.validate()
    p.values[..., 0].sum().backward()
    assert x.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="side channel"):
        Program(x.softmax(-1), p.mask).validate()


def test_fresh_factory_reproducible_independent_and_no_alias():
    a = fresh_consumer(TinyConsumer, 1)
    b = fresh_consumer(TinyConsumer, 2)
    c = fresh_consumer(TinyConsumer, 1)
    assert not torch.equal(a.weight, b.weight)
    assert torch.equal(a.weight, c.weight)
    assert a.weight.data_ptr() != c.weight.data_ptr()


def test_adam_matches_pytorch_and_retains_higher_order_gradient():
    x = torch.tensor([0.7, -0.3], requires_grad=True)
    outer = torch.tensor(1.2, requires_grad=True)
    params = {"x": x}
    state = None
    reference = nn.Parameter(x.detach().clone())
    opt = torch.optim.Adam([reference], lr=0.02)
    for _ in range(3):
        grad = torch.autograd.grad(
            ((params["x"] * outer) ** 2).sum(), params["x"], create_graph=True
        )[0]
        params, state = differentiable_adam_step(params, {"x": grad}, state, lr=0.02)
        opt.zero_grad()
        ((reference * outer.detach()) ** 2).sum().backward()
        opt.step()
    assert torch.allclose(params["x"], reference, atol=1e-7)
    assert torch.autograd.grad(params["x"].sum(), outer)[0].abs() > 0


def test_acquisition_freezes_producer_and_rejects_test_inner_data():
    p = TinyProducer()
    before = {k: v.clone() for k, v in p.state_dict().items()}
    cfg = TrainConfig(updates=2, batch_size=2, checkpoints=(0, 1, 2), learning_rate=0.01)
    result = acquire(
        p, TinyConsumer, SymbolicAdapter(strict=False), records(), records("val_id"), cfg, seed=7
    )
    assert [r["updates"] for r in result.curve] == [0, 1, 2]
    assert all(torch.equal(v, p.state_dict()[k]) for k, v in before.items())
    with pytest.raises(ValueError, match="inner"):
        acquire(
            p,
            TinyConsumer,
            SymbolicAdapter(strict=False),
            records("test_ood"),
            records("val_id"),
            cfg,
            seed=7,
        )


def test_outer_query_not_inner_and_gradient_depends_on_acquisition():
    p = TinyProducer()
    cfg = TrainConfig(updates=2, batch_size=2, checkpoints=(1, 2), learning_rate=0.02)
    before = {k: v.clone() for k, v in p.state_dict().items()}
    objective, log = meta_objective(
        p,
        TinyConsumer,
        SymbolicAdapter(strict=False),
        records(),
        records("train_outer_query"),
        cfg,
        seeds=(3, 4),
    )
    objective.backward()
    assert p.weight.grad is not None and p.weight.grad.abs().sum() > 0
    assert all(torch.equal(v, p.state_dict()[k]) for k, v in before.items())
    assert log["learner_seeds"] == [3, 4]
    with pytest.raises(ValueError, match="outer"):
        meta_objective(
            p,
            TinyConsumer,
            SymbolicAdapter(strict=False),
            records(),
            records("test_ood"),
            cfg,
            seeds=(3, 4),
        )
    with pytest.raises(ValueError, match="distinct"):
        meta_objective(
            p,
            TinyConsumer,
            SymbolicAdapter(strict=False),
            records(),
            records("train_outer_query"),
            cfg,
            seeds=(3, 3),
        )
