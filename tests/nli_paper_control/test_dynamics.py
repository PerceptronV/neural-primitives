import copy
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from experiments.nli_paper_control.dynamics import (
    DynamicsProbe,
    behavioural_distance,
    gradient_balance,
    one_step,
    reuse_coefficient,
)
from experiments.nli_paper_control.hardening import execute
from experiments.nli_paper_control.model import make_pair, objective
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash
from language_regularisation.models.symbolic import SymbolicConfig


def pair():
    cfg = SymbolicConfig(observation_vocab=7, max_observation_length=4, width=8,
                         heads=2, feedforward=16, encoder_layers=1, executor_layers=1,
                         alphabet_size=5, program_length=2, consumer_mode='categorical',
                         channel='relaxed', sample_relaxed=True)
    annealing = {'strategy': 'exponential', 'steps': 3,
                 'producer': {'start': 8., 'end': .1},
                 'interpreter': {'start': 2., 'end': .5}}
    return make_pair(cfg, annealing)


def test_reuse_schedule_boundaries_and_legacy_default():
    cfg = {'reuse_weight': 1e-5, 'reuse_schedule': {'strategy': 'linear',
           'start': 1e-5, 'end': 1e-3, 'start_update': 20000, 'end_update': 80000}}
    assert reuse_coefficient(cfg, 1) == reuse_coefficient(cfg, 20000) == 1e-5
    assert reuse_coefficient(cfg, 50000) == pytest.approx(.000505)
    assert reuse_coefficient(cfg, 80000) == reuse_coefficient(cfg, 100000) == 1e-3
    assert reuse_coefficient({'reuse_weight': 1e-5}, 999) == 1e-5
    for key, value in [('end', -1), ('end', float('nan')), ('end_update', 20000)]:
        bad = copy.deepcopy(cfg)
        bad['reuse_schedule'][key] = value
        with pytest.raises(ValueError):
            reuse_coefficient(bad, 1)


def test_one_step_matches_full_interpreter_trace_and_skip():
    _, d = pair()
    d.eval()
    x = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    codes = torch.tensor([[0, 2], [3, 1]])
    v = F.one_hot(codes, d.config.alphabet_size).float()
    p = Program(v, torch.ones(codes.shape, dtype=torch.bool), d.config.channel)
    _, states = execute(d, x, p, trace=True)
    actual = one_step(d, states[0], codes[:, 0], d.config.temperature)
    torch.testing.assert_close(actual, states[1], rtol=0, atol=0)
    torch.testing.assert_close(actual[0], states[0][0], rtol=0, atol=0)


def test_probe_preserves_rng_weights_modes_and_removes_temperature_confound(tmp_path):
    torch.manual_seed(37)
    g, d = pair()
    raw = torch.randint(0, 6, (8, 4, 4), dtype=torch.uint8)
    arrays = {'x': raw, 'y': raw.roll(1, dims=-1)}
    probe = DynamicsProbe(arrays, {'seed': 4, 'episodes': 6, 'raw_states': 2},
                          tmp_path / 'probe', device='cpu')
    before = module_hash(g), module_hash(d)
    rng = torch.get_rng_state().clone()
    probe.observe(g, d, 0)
    d.config = replace(d.config, temperature=.5)
    report = probe.observe(g, d, 1)
    assert torch.equal(rng, torch.get_rng_state())
    assert (module_hash(g), module_hash(d)) == before
    assert g.training and d.training and d.config.temperature == .5
    assert report['programme_reassignment_fraction'] == 0
    assert report['behaviour_js_bits_all_symbols'] == 0
    assert len(set(report['cross_checkpoint_accuracy'].values())) == 1
    # A real parameter intervention is visible to the behaviour probe.
    with torch.no_grad():
        d.readout.bias[1] += 4
    report = probe.observe(g, d, 2)
    assert report['behaviour_js_bits_all_symbols'] > 0
    assert report['symbol_metrics']['js_bits'][0] == 0  # Exact skip negative control.


def test_gradient_logging_leaves_training_update_identical():
    torch.manual_seed(18)
    g, d = pair()
    x = torch.randint(1, 7, (3, 4, 4))
    y = x.roll(1, dims=-1)
    clone_g, clone_d = copy.deepcopy(g), copy.deepcopy(d)
    rng = torch.get_rng_state().clone()
    a, _ = objective(g, d, x, y, .001)
    a.backward()
    torch.set_rng_state(rng)
    b, detail = objective(clone_g, clone_d, x, y, .001, return_components=True)
    balance = gradient_balance(detail['nll_graph'], detail['reuse_graph'], clone_g, .001)
    assert balance['generator_reuse_gradient_norm_weighted'] >= 0
    b.backward()
    for left, right in zip(list(g.parameters()) + list(d.parameters()),
                           list(clone_g.parameters()) + list(clone_d.parameters())):
        torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)


def test_behaviour_distance_has_known_limits():
    a = torch.tensor([[[[1., 0.]]]])
    b = a.flip(-1)
    assert behavioural_distance(a, a)['js_bits'].item() == 0
    metrics = behavioural_distance(a, b)
    assert metrics['js_bits'].item() == 1
    assert metrics['position_change'].item() == 1
