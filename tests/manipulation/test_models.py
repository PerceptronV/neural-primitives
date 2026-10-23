import pytest
import torch

from language_regularisation.common.interfaces import Program
from language_regularisation.models.manipulation import (
    ACTConsumer,
    ExemplarProducer,
    OracleFactorProducer,
)


def test_hard_forward_producer_gradient_and_consumer_ownership():
    torch.manual_seed(5)
    producer = ExemplarProducer(alphabet=4, slots=3)
    consumer = ACTConsumer(alphabet=4, slots=3, layers=1, horizon=2)
    p = producer(torch.randn(2, 3, 128, 128))
    p.validate()
    loss = consumer(torch.randn(2, 3, 128, 128), torch.randn(2, 7), p).square().mean()
    loss.backward()
    assert producer.head[-1].weight.grad.abs().sum() > 0
    assert consumer.symbols.grad.abs().sum() > 0
    assert not set(map(id, producer.parameters())) & set(map(id, consumer.parameters()))
    assert loss.isfinite()


def test_no_continuous_sidechannel_and_independent_resets():
    model = ACTConsumer(alphabet=4, slots=3, layers=1, horizon=2).eval()
    p = ExemplarProducer(alphabet=4, slots=3)(torch.zeros(1, 3, 128, 128))
    scene, state = torch.zeros(1, 3, 128, 128), torch.zeros(1, 7)
    a = model(scene, state, p)
    p.diagnostics["exemplar_features"] = torch.randn(1, 4096)
    torch.testing.assert_close(a, model(scene, state, p))
    with pytest.raises(ValueError):
        model(
            scene, state, Program(torch.full((1, 3, 4), 0.25), torch.ones(1, 3, dtype=torch.bool))
        )
    continuous = ExemplarProducer(alphabet=4, slots=3, channel="continuous")
    cp = continuous(torch.randn(1, 3, 128, 128))
    assert cp.channel == "continuous" and (cp.values < 0).any()
    assert ACTConsumer(alphabet=4, slots=3, channel="continuous", layers=1, horizon=2)(
        scene, state, cp
    ).shape == (1, 2, 7)


def test_oracle_only_accepts_explicit_factors():
    oracle = OracleFactorProducer()
    p = oracle(torch.tensor([[1, 2, 3]]))
    assert p.ids.tolist() == [[1, 2, 3]]
    with pytest.raises(ValueError):
        oracle(torch.zeros(1, 3, 128, 128))


def test_padding_has_zero_weight_and_cvae_inference_is_deterministic():
    from language_regularisation.models.manipulation import CVAEACTConsumer, masked_l1

    predicted = torch.ones(2, 3, 7, requires_grad=True)
    target = torch.zeros_like(predicted)
    valid = torch.tensor([[True, False, False], [True, True, False]])
    loss = masked_l1(predicted, target, valid)
    loss.backward()
    assert predicted.grad[~valid].count_nonzero() == 0
    assert loss.item() == 1.0
    with pytest.raises(ValueError):
        masked_l1(predicted, target, torch.zeros_like(valid))
    producer = ExemplarProducer()
    program = producer(torch.randn(1, 3, 128, 128))
    model = CVAEACTConsumer(horizon=2, layers=1).eval()
    scene = torch.zeros(1, 3, 128, 128)
    state = torch.zeros(1, 7)
    torch.testing.assert_close(model(scene, state, program), model(scene, state, program))


def test_consumer_update_has_a_higher_order_producer_dependency():
    from torch.func import functional_call

    producer = ExemplarProducer()
    consumer = ACTConsumer(horizon=2, layers=1, dropout=0)
    image = torch.randn(1, 3, 128, 128)
    state = torch.randn(1, 7)
    program = producer(image)
    parameters = dict(consumer.named_parameters())
    loss = consumer(image, state, program).square().mean()
    gradient = torch.autograd.grad(loss, parameters.values(), create_graph=True)
    updated = {name: p - 0.01 * g for (name, p), g in zip(parameters.items(), gradient)}
    query = functional_call(consumer, updated, (image, state, producer(image))).square().mean()
    g = torch.autograd.grad(query, producer.head[-1].weight)[0]
    assert torch.isfinite(g).all() and g.abs().sum() > 0


def test_rollout_freezes_one_code_and_restores_module_modes():
    from types import SimpleNamespace

    import numpy as np

    from language_regularisation.data.manipulation.categories import Category
    from language_regularisation.data.manipulation.episodes import Normalisation
    from language_regularisation.evaluation.manipulation.rollouts import evaluate_policy

    class P(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return Program(torch.ones(1, 1, 1), torch.ones(1, 1, dtype=torch.bool))

    class C(torch.nn.Module):
        horizon = 20

        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, scene, state, program):
            self.calls += 1
            return torch.zeros(1, 20, 7)

    class World:
        config = SimpleNamespace(max_steps=11)
        steps = 0
        selected_target = False
        scene = SimpleNamespace(target=Category(0, 0, 0), family_id="fixed", split="test_id")

        def observe(self):
            return {"scene": np.zeros((128, 128, 3), np.uint8), "state": np.zeros(7)}

        def step(self, action):
            self.steps += 1
            return self.observe(), self.evaluate_status()

        def evaluate_status(self):
            return {"success": False, "terminated": self.steps >= 11}

        def provenance(self):
            return {}

    producer = P()
    consumer = C()
    norm = Normalisation(np.zeros(7), np.ones(7), np.zeros(7), np.ones(7), ())
    evaluate_policy(World(), producer, consumer, norm, np.zeros((128, 128, 3), np.uint8))
    assert producer.calls == 1 and consumer.calls == 3
    assert producer.training and consumer.training


def test_validation_is_compatible_with_actual_flop_accounting():
    from torch.utils.flop_counter import FlopCounterMode

    producer = ExemplarProducer().eval()
    consumer = ACTConsumer(layers=1, horizon=2).eval()
    image = torch.zeros(1, 3, 128, 128)
    state = torch.zeros(1, 7)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        result = consumer(image, state, producer(image))
    assert result.shape == (1, 2, 7) and counter.get_total_flops() > 0
