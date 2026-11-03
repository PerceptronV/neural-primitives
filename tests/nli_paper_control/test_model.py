"""Exact objective and boundary guards for the paper-interpreter control."""
import copy

import pytest
import torch
import torch.nn.functional as F

from experiments.nli_paper_control.model import loo_embeddings, make_pair, objective
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.models.symbolic.nli.objectives import leave_one_out


def config(channel="discrete"):
    return SymbolicConfig(observation_vocab=12, max_observation_length=6, width=8, heads=2,
                          feedforward=16, encoder_layers=1, executor_layers=1, alphabet_size=7,
                          program_length=2, channel=channel, consumer_mode="categorical")


@pytest.mark.parametrize("channel", ["discrete", "relaxed"])
def test_all_fold_loss_and_all_parameter_gradients_match_reference(channel):
    torch.manual_seed(3)
    producer, consumer = make_pair(config(channel))
    rp, rc = copy.deepcopy(producer), copy.deepcopy(consumer)
    x, y = torch.randint(1, 12, (3, 4, 6)), torch.randint(1, 12, (3, 4, 6))
    loss, _ = objective(producer, consumer, x, y)
    # The legacy adapter averages token losses; restore sequence NLL without scaling reuse.
    reference = leave_one_out(rp, rc, x, y, reuse_weight=1e-5 / x.shape[-1]) * x.shape[-1]
    torch.testing.assert_close(loss, reference, rtol=2e-6, atol=2e-6)
    loss.backward()
    reference.backward()
    for actual, expected in zip(list(producer.parameters()) + list(consumer.parameters()),
                                list(rp.parameters()) + list(rc.parameters())):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-4, atol=3e-6)


def test_fold_excludes_its_entire_input_output_pair():
    producer, _ = make_pair(config("relaxed"))
    x, y = torch.randint(1, 12, (2, 4, 6)), torch.randint(1, 12, (2, 4, 6))
    before = loo_embeddings(producer, x, y)[:, 2].detach()
    x[:, 2] = torch.randint(1, 12, (2, 6))
    y[:, 2] = torch.randint(1, 12, (2, 6))
    torch.testing.assert_close(before, loo_embeddings(producer, x, y)[:, 2], rtol=0, atol=0)


def test_normalisation_is_after_head_and_matches_cube_rule():
    producer, _ = make_pair(config())
    inputs = torch.randn(5, 2, 8)
    raw = producer.head(inputs)
    program = producer.from_embeddings(inputs)
    scores = program.diagnostics["normalised_scores"]
    torch.testing.assert_close(scores, F.layer_norm(raw, (7,), eps=1e-4))
    assert not list(producer.score_norm.parameters())
    program.validate(hard=True)
    assert torch.equal(program.ids, raw.argmax(-1))
    torch.testing.assert_close(program.diagnostics["probabilities"], scores.softmax(-1))


def test_categorical_skip_preserves_observation_distribution():
    _, consumer = make_pair(config())
    from language_regularisation.common.interfaces import Program

    x = torch.randint(1, 12, (2, 6))
    values = F.one_hot(torch.zeros(2, 2, dtype=torch.long), 7).float()
    p = Program(values, torch.ones(2, 2, dtype=torch.bool), "discrete")
    assert torch.equal(consumer(x, p).argmax(-1), x)
    assert not hasattr(consumer, "encoder")  # no retained latent input bank
