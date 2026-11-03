"""Guard separate schedules, reparameterised samples and deterministic assessment."""
import copy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from experiments.nli_paper_control.model import make_pair, objective, set_temperatures, temperatures
from tests.nli_paper_control.test_model import config

SCHEDULE = {"strategy": "exponential", "steps": 100000,
            "producer": {"start": 8., "end": .5}, "interpreter": {"start": 2., "end": .5}}


def test_compose_schedule_endpoints_and_geometric_midpoint():
    assert temperatures(SCHEDULE, 0) == temperatures(SCHEDULE, 1) == {"producer": 8., "interpreter": 2.}
    assert temperatures(SCHEDULE, 100000) == temperatures(SCHEDULE, 200000) == {"producer": .5, "interpreter": .5}
    middle = temperatures(SCHEDULE, 50000.5)
    assert middle == {"producer": 2., "interpreter": 1.}
    with pytest.raises(ValueError):
        temperatures({**SCHEDULE, "strategy": "linear"}, 1)
    with pytest.raises(ValueError):
        temperatures({**SCHEDULE, "producer": {"start": float('nan'), "end": .5}}, 1)


def test_producer_matches_soft_gumbel_values_and_gradients_exactly():
    cfg = replace(config("relaxed"), sample_relaxed=True)
    producer, _ = make_pair(cfg, SCHEDULE)
    reference = copy.deepcopy(producer)
    x = torch.randn(3, 2, 8)
    weights = torch.randn(3, 2, 7)
    torch.manual_seed(47)
    actual = producer.from_embeddings(x)
    torch.manual_seed(47)
    scores = reference.score_norm(reference.head(x))
    expected = F.gumbel_softmax(scores, tau=8., hard=False, dim=-1)
    torch.testing.assert_close(actual.values, expected, rtol=0, atol=0)
    assert ((actual.values > 0) & (actual.values < 1)).all()
    (actual.values * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(producer.head.weight.grad, reference.head.weight.grad, rtol=0, atol=0)
    assert producer.head.weight.grad.norm() > 0


def test_both_modules_sample_soft_with_separate_temperatures_and_eval_has_no_rng():
    cfg = replace(config("relaxed"), sample_relaxed=True)
    p, c = make_pair(cfg, SCHEDULE)
    x, y = torch.randint(1, 12, (3, 4, 6)), torch.randint(1, 12, (3, 4, 6))
    with patch('torch.nn.functional.gumbel_softmax', wraps=F.gumbel_softmax) as sample:
        loss, _ = objective(p, c, x, y)
        loss.backward()
        assert [call.kwargs['tau'] for call in sample.call_args_list] == [8., 2., 2.]
        assert all(call.kwargs['hard'] is False for call in sample.call_args_list)
    assert p.head.weight.grad.norm() > 0 and c.readout.weight.grad.norm() > 0
    set_temperatures(p, c, SCHEDULE, 100000)
    p.eval(); c.eval()
    rng = torch.get_rng_state().clone()
    with patch('torch.nn.functional.gumbel_softmax', side_effect=AssertionError('Evaluation sampled')):
        a = p(x[:, :3], y[:, :3]); out = c(x[:, 3], a)
        b = p(x[:, :3], y[:, :3])
        assert torch.equal(out, c(x[:, 3], b))
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(a.values, (a.diagnostics['normalised_scores'] / .5).softmax(-1))


def test_gumbel_rejects_accidental_straight_through_or_missing_noise():
    with pytest.raises(ValueError, match='without STE'):
        make_pair(config(), SCHEDULE)
    with pytest.raises(ValueError, match='without STE'):
        make_pair(replace(config('relaxed'), sample_relaxed=True, categorical_state='hard'), SCHEDULE)
