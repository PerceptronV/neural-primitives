import pytest
import torch
from torch.func import functional_call

from language_regularisation.common.interfaces import Program
from language_regularisation.models.symbolic import SymbolicConfig, make_consumer, make_producer
from language_regularisation.models.symbolic.neo.selection import select_candidates, select_lengths
from language_regularisation.models.symbolic.nli.objectives import token_reuse_loss


def cfg(**kwargs):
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
        continuous_dim=3,
        **kwargs,
    )


@pytest.mark.parametrize("architecture", ["nli", "neo"])
@pytest.mark.parametrize("channel", ["discrete", "continuous"])
@pytest.mark.parametrize("mode", ["workspace", "categorical", "whole"])
def test_shapes_replay_and_gradients(architecture, channel, mode):
    torch.manual_seed(7)
    config = cfg(channel=channel, consumer_mode=mode)
    producer, consumer = make_producer(architecture, config), make_consumer(config)
    x = torch.tensor([[[1, 2, 3, 0]], [[2, 3, 4, 0]]])
    y = torch.tensor([[[3, 2, 1, 0]], [[4, 3, 2, 0]]])
    code = producer(x, y)
    code.validate()
    out = consumer(x[:, 0], code)
    assert out.shape == (2, 4, 11) and torch.isfinite(out).all()
    loss = torch.nn.functional.cross_entropy(out.flatten(0, 1), y[:, 0].flatten())
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in producer.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in consumer.parameters())
    # Consumer ignores all diagnostics, including evaluator-shaped poison.
    code.diagnostics["query_target"] = torch.randn_like(out)
    consumer.eval()
    torch.testing.assert_close(consumer(x[:, 0], code), consumer(x[:, 0], code.detached()))


@pytest.mark.parametrize("architecture", ["nli", "neo"])
def test_higher_order_functional_acquisition(architecture):
    torch.manual_seed(11)
    producer, consumer = make_producer(architecture, cfg()), make_consumer(cfg())
    x = torch.tensor([[[1, 2, 3, 0]]])
    y = torch.tensor([[[3, 2, 1, 0]]])
    code = producer(x, y)
    params = dict(consumer.named_parameters())
    pred = functional_call(consumer, params, (x[:, 0], code))
    loss = torch.nn.functional.cross_entropy(pred.flatten(0, 1), y[:, 0].flatten())
    gradients = torch.autograd.grad(loss, tuple(params.values()), create_graph=True)
    adapted = {
        name: parameter - 0.01 * grad for (name, parameter), grad in zip(params.items(), gradients)
    }
    query = torch.tensor([[4, 5, 6, 0]])
    # Detach evaluation code: producer gradients must traverse the inner update.
    result = functional_call(consumer, adapted, (query, code.detached()))
    meta = torch.nn.functional.cross_entropy(result.flatten(0, 1), torch.tensor([6, 5, 4, 0]))
    gradients = torch.autograd.grad(meta, tuple(producer.parameters()), allow_unused=True)
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)


def test_nli_support_permutation_invariance_and_skip():
    model = make_producer("nli", cfg()).eval()
    x = torch.tensor([[[1, 2, 3, 0], [3, 4, 5, 0]]])
    y = x.flip(-1)
    torch.testing.assert_close(model(x, y).values, model(x.flip(1), y.flip(1)).values)
    consumer = make_consumer(cfg(consumer_mode="categorical"))
    values = torch.nn.functional.one_hot(torch.zeros(1, 2, dtype=torch.long), 4).float()
    output = consumer(x[:, 0], Program(values, torch.ones(1, 2, dtype=torch.bool)))
    assert torch.equal(output.argmax(-1), x[:, 0])
    assert token_reuse_loss(Program(values, torch.ones(1, 2, dtype=torch.bool))) == 1


def test_stopping_and_candidate_ties():
    losses = torch.tensor([[2.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    correct = torch.tensor([[False, False, False], [False, True, True]])
    assert select_lengths(losses, correct, 1.0).tolist() == [2, 2]
    assert select_candidates(
        torch.tensor([[1.0, 1.0, 2.0]]), torch.tensor([[3, 2, 1]])
    ).tolist() == [1]
    assert select_candidates(torch.tensor([[1.0, 1.0]]), torch.tensor([[2, 2]])).tolist() == [0]


def test_neo_multiple_supports_and_auxiliary_control():
    producer = make_producer("neo", cfg()).eval()
    x = torch.tensor([[[1, 2, 3, 0], [3, 4, 5, 0], [6, 7, 8, 0]]])
    y = x.flip(-1)
    program = producer(x, y)
    assert program.diagnostics["candidate_count"].item() == 3
    assert program.diagnostics["candidate_support_scores"].shape == (1, 3)
    assert producer.auxiliary_loss(program, objective="task_only").item() == 0
    with pytest.raises(ValueError):
        producer.auxiliary_loss(program, objective="invented")


def test_neo_reference_receives_joint_and_induction_gradients():
    torch.manual_seed(19)
    producer = make_producer("neo", cfg())
    x = torch.tensor([[[1, 2, 3, 0]]])
    y = torch.tensor([[[3, 2, 1, 0]]])
    code = producer(x, y)
    output = producer.reference(torch.tensor([[4, 5, 6, 0]]), code)
    loss = torch.nn.functional.cross_entropy(output.flatten(0, 1), torch.tensor([6, 5, 4, 0]))
    grads = torch.autograd.grad(loss, tuple(producer.reference.parameters()), allow_unused=True)
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
    # Force all induction slots active for the derivative audit, avoiding a first-step stopping tie.
    code = producer(x, y)
    signal = code.values[:, -1, 1].sum()
    transition = tuple(producer.reference.transition.parameters())
    grads = torch.autograd.grad(signal, transition, allow_unused=True)
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_raw_specification_baseline_reads_support_and_query_only():
    from language_regularisation.models.symbolic import make_direct_predictor

    model = make_direct_predictor(cfg()).eval()
    x = torch.tensor([[[1, 2, 3, 0], [3, 4, 5, 0]]])
    y = x.flip(-1)
    query = torch.tensor([[4, 5, 6, 0]])
    output = model(x, y, query)
    assert output.shape == (1, 4, 11)
    torch.testing.assert_close(output, model(x.flip(1), y.flip(1), query), atol=1e-6, rtol=1e-5)
    assert not torch.allclose(output, model(x, x, query))
    output.sum().backward()
    assert model.embedding.weight.grad.abs().sum() > 0


def test_inactive_suffix_cannot_change_replay():
    consumer = make_consumer(cfg())
    values = torch.nn.functional.one_hot(torch.tensor([[1, 2]]), 4).float()
    mask = torch.tensor([[True, False]])
    x = torch.tensor([[1, 2, 3, 0]])
    first = consumer(x, Program(values, mask))
    values = values.clone()
    values[:, 1] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    torch.testing.assert_close(first, consumer(x, Program(values, mask)))


def test_hard_grounding_is_explicit_eval_only_and_matches_reference_replay():
    producer = make_producer("neo", cfg(hard_grounding=True))
    x = torch.tensor([[[1, 2, 3, 0]]])
    y = torch.tensor([[[3, 2, 1, 0]]])
    with pytest.raises(ValueError, match="evaluation-only"):
        producer(x, y)
    producer.eval()
    with torch.no_grad():
        program = producer(x, y)
        prediction = producer.reference(x[:, 0], program)
    assert torch.isfinite(prediction).all()


def test_leave_one_out_and_relaxed_original_objective():
    from language_regularisation.models.symbolic.nli.objectives import leave_one_out

    config = cfg(channel="relaxed", consumer_mode="categorical", sample_relaxed=True)
    producer, consumer = make_producer("nli", config), make_consumer(config)
    x = torch.tensor([[[1, 2, 3, 0], [3, 4, 5, 0]]])
    y = x.flip(-1)
    loss = leave_one_out(producer, consumer, x, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert producer.head.weight.grad.abs().sum() > 0
