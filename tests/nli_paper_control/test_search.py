"""Search changes only latent programs, selects on supports and retains failures."""
import copy
import inspect
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.nli_paper_control.data import checksum
from experiments.nli_paper_control.model import make_pair
from experiments.nli_paper_control.search import execute_program, search_support, support_nll
from experiments.nli_paper_control.search_run import (
    CONDITIONS,
    select_tasks,
    summary,
    verify_record,
)
from language_regularisation.common.provenance import module_hash
from tests.nli_paper_control.test_model import config


def search_config():
    return {'starts': 5, 'chunk_size': 3, 'steps': 3, 'learning_rate': .1, 'initial_std': 1.,
            'annealing': {'strategy': 'exponential', 'steps': 3,
                          'producer': {'start': 8., 'end': .5}, 'interpreter': {'start': 2., 'end': .5}}}


def pair():
    return make_pair(replace(config('relaxed'), sample_relaxed=True), search_config()['annealing'])


def test_search_freezes_networks_reproduces_rng_and_has_no_query_interface():
    torch.manual_seed(77)
    p, c = pair(); p.eval(); c.train()
    before = [module_hash(p), module_hash(c)]
    configs = [p.config, c.config]
    flags = [v.requires_grad for m in (p, c) for v in m.parameters()]
    x, y = torch.randint(1, 12, (3, 6)), torch.randint(1, 12, (3, 6))
    rng = torch.get_rng_state().clone()
    a = search_support(p, c, x, y, search_config(), seed=91)
    assert torch.equal(rng, torch.get_rng_state())
    b = search_support(p, c, x, y, search_config(), seed=91)
    assert before == [module_hash(p), module_hash(c)]
    assert configs == [p.config, c.config] and not p.training and c.training
    assert flags == [v.requires_grad for m in (p, c) for v in m.parameters()]
    assert all(v.grad is None for m in (p, c) for v in m.parameters())
    for name in a['programs']:
        assert torch.equal(a['programs'][name], b['programs'][name])
    assert a['costs']['gradient_candidate_updates'] == 15
    assert a['initial_support_nll'].shape == a['final_support_nll'].shape == (5,)
    for name, losses in [('prior', a['initial_support_nll']), ('search', a['final_support_nll'])]:
        minimum = min(a['support_nll']['direct'], float(losses.min()))
        assert a['support_nll'][name] == minimum
    assert a['trace'][0]['trace'][0]['latent_gradient_norm'] > 0
    assert not any('query' in name for name in inspect.signature(search_support).parameters)


def test_exception_restores_frozen_flags_modes_temperatures_and_rng():
    p, c = pair(); p.eval(); c.eval()
    configs = [p.config, c.config]
    x = torch.randint(1, 12, (3, 6))
    rng = torch.get_rng_state().clone()
    with patch.object(c, 'forward', side_effect=RuntimeError('deliberate failure')), pytest.raises(RuntimeError, match='deliberate'):
        search_support(p, c, x, x, search_config(), seed=90)
    assert all(v.requires_grad for m in (p, c) for v in m.parameters())
    assert not p.training and not c.training
    assert configs == [p.config, c.config] and torch.equal(rng, torch.get_rng_state())


def test_candidate_objectives_and_gradients_are_independent():
    p, c = pair(); p.eval(); c.eval()
    x, y = torch.randint(1, 12, (3, 6)), torch.randint(1, 12, (3, 6))
    e = torch.randn(2, 2, 8, requires_grad=True)
    a = support_nll(c, x, y, p.from_embeddings(e))
    a.sum().backward(); expected = e.grad.clone()
    for i in range(2):
        f = e.detach()[i:i+1].clone().requires_grad_(True)
        b = support_nll(c, x, y, p.from_embeddings(f))
        torch.testing.assert_close(b[0], a[i])
        b.sum().backward()
        torch.testing.assert_close(f.grad[0], expected[i], atol=1e-7, rtol=1e-4)


def test_selection_is_fixed_without_labels_and_record_audit_rejects_changes(tmp_path):
    manifest = {'counts': {'test_id': 20, 'test_ood': 20}}
    cfg = {'partitions': {'test_id': 3, 'test_ood': 5}, 'seed': 7}
    tasks = select_tasks(manifest, cfg)
    assert tasks == select_tasks(manifest, cfg) and len(tasks) == 8
    assert len({(t['partition'], t['index']) for t in tasks}) == 8
    saved = {'query_y': np.array([[1, 2], [2, 1]]), 'initial_support_nll': np.array([2., 1.]),
             'final_support_nll': np.array([.5, 2.])}
    saved.update({f'{condition}_predictions': np.array([[1, 2], [0, 0]]) for condition in CONDITIONS})
    np.savez(tmp_path / 'task.npz', **saved)
    record = {**tasks[0], 'array_file': 'task.npz', 'files': {'task.npz': checksum(tmp_path / 'task.npz')},
              'support_nll': {'direct': 3., 'prior': 1., 'search': .5},
              'candidate_indices': {'prior': 1, 'search': 0}, 'queries': 2, 'search_seconds': 1.,
              'scores': {condition: {'correct': 1} for condition in CONDITIONS}}
    verify_record(tmp_path, record)
    broken = copy.deepcopy(record); broken['candidate_indices']['search'] = 1
    with pytest.raises(ValueError, match='support-only'):
        verify_record(tmp_path, broken)
    broken = copy.deepcopy(record); broken['scores']['search']['correct'] = 2
    with pytest.raises(ValueError, match='readback'):
        verify_record(tmp_path, broken)
    report = summary([record], cfg)
    assert report['rows'][0]['queries'] == 2 and report['rows'][0]['correct'] == 1


def test_hard_projection_is_secondary_and_leaves_soft_program_intact():
    _, c = pair(); c.eval()
    values = torch.randn(2, 7).softmax(-1); before = values.clone()
    x = torch.randint(1, 12, (3, 6))
    soft = execute_program(c, x, values)
    hard = execute_program(c, x, values, hard=True)
    assert soft.shape == hard.shape == x.shape and torch.equal(before, values)


def test_expanded_selection_excludes_pilot_and_survives_sorted_json():
    import json

    manifest = {'counts': {'test_id': 30, 'test_ood': 50}}
    cfg = {'partitions': {'test_id': 5, 'test_ood': 11}, 'seed': 7, 'selection_seed': 8,
           'partition_order': ['test_ood', 'test_id'],
           'excluded_tasks': {'test_id': [1, 3, 4], 'test_ood': [0, 2, 5, 8]}}
    tasks = select_tasks(manifest, cfg)
    assert tasks == select_tasks(manifest, json.loads(json.dumps(cfg, sort_keys=True)))
    assert [t['partition'] for t in tasks] == ['test_ood'] * 11 + ['test_id'] * 5
    assert all(t['index'] not in cfg['excluded_tasks'][t['partition']] for t in tasks)
    alternate = select_tasks(manifest, {**cfg, 'selection_seed': 9})
    seeds = {(t['partition'], t['index']): t['seed'] for t in tasks + alternate}
    assert all(t['seed'] == seeds[(t['partition'], t['index'])] for t in tasks + alternate)
    assert tasks != alternate


@pytest.mark.parametrize('change', [
    {'partition_order': ['test_id', 'test_id']},
    {'excluded_tasks': {'foreign': [0]}},
    {'excluded_tasks': {'test_id': [0, 0]}},
    {'excluded_tasks': {'test_id': [9]}},
    {'partitions': {'test_id': 4}, 'excluded_tasks': {'test_id': [0, 1]}},
])
def test_invalid_expansion_does_not_silently_reduce_or_replace_tasks(change):
    cfg = {'partitions': {'test_id': 3}, 'seed': 7, **change}
    with pytest.raises(ValueError):
        select_tasks({'counts': {'test_id': 5}}, cfg)
