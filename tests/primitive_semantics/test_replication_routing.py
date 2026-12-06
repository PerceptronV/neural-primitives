"""Calibration-only routing guards for the prospectively bounded replication."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from primitive_semantics_replication import (
    prefix_requires_pairs, identity_protocol_candidate, pair_requires_heldout,
)


def test_large_library_rejected_prefixes_do_not_reach_suffix_tests():
    identities = {7: .989, 9: .99, 11: 1.0}
    evaluated = [(prefix, suffix) for prefix, identity in identities.items()
                 if prefix_requires_pairs(65, identity) for suffix in (1, 2)]
    assert evaluated == [(9, 1), (9, 2), (11, 1), (11, 2)]
    # The historical small-library path remains exhaustive, including negatives.
    assert all(prefix_requires_pairs(64, identity) for identity in identities.values())


def test_every_qualified_calibration_pair_receives_heldout_interventions():
    calibration = [(1., 1., 1.), (.99, .999, .5), (.989, 1., 1.),
                   (1., .9989, 1.), (1., 1., .4999)]
    qualified = [identity_protocol_candidate(*row) for row in calibration]
    assert qualified == [True, True, False, False, False]
    assert [pair_requires_heldout(65, *row) for row in calibration] == qualified
    assert all(pair_requires_heldout(64, *row) for row in calibration)
    # Scores from a favourable or adverse held-out outcome cannot enter the API.
    for heldout_score in (0., 1.):
        with pytest.raises(TypeError):
            pair_requires_heldout(65, 1., 1., 1., heldout_score=heldout_score)


def test_ht_choice_uses_calibration_then_lexicographic_order_not_heldout_scores():
    from primitive_semantics_replication_boundary import ht_candidates
    identity = list(range(20))
    form = {'offset': 0, 'permutation': identity[:5][::-1] + identity[5:15] + identity[15:][::-1]}
    rows = [
        {'prefix': 9, 'suffix': 9, 'identity_protocol_candidate': True, 'fit': form, 'conditions': {'heldout': 1.}},
        {'prefix': 7, 'suffix': 8, 'identity_protocol_candidate': True, 'fit': form, 'conditions': {'heldout': 0.}},
        {'prefix': 1, 'suffix': 1, 'identity_protocol_candidate': False, 'fit': form, 'conditions': {'heldout': 1.}},
    ]
    assert ht_candidates(rows) == [(7, 8), (9, 9)]
    assert ht_candidates([rows[2]]) == []  # No fallback to a failed calibration pair.


def test_materialised_control_matches_official_forward_and_is_contiguous():
    import numpy as np
    import torch
    from primitive_semantics_replication import FullExecutor
    from experiments.nli_paper_control.model import make_pair
    from language_regularisation.models.symbolic import SymbolicConfig
    torch.manual_seed(49)
    config = SymbolicConfig(observation_vocab=101, max_observation_length=20, width=16,
                            heads=2, feedforward=32, executor_layers=1, encoder_layers=1,
                            alphabet_size=4, program_length=4, channel='relaxed',
                            consumer_mode='categorical', categorical_state='soft')
    _, consumer = make_pair(config)
    ex = FullExecutor.__new__(FullExecutor)
    ex.d, ex.device, ex.dtype = consumer.eval(), 'cpu', consumer.embedding.dtype
    ex.original_ids = list(range(4))
    memory_layouts = []
    def capture(module, args, kwargs):
        memory_layouts.append((kwargs['memory'].is_contiguous(), kwargs['memory'].stride(0)))
    hook = consumer.transition[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        with torch.no_grad():
            check = ex.verify(np.random.default_rng(17).integers(0, 100, (3, 20)), [1, 2])
        assert check['argmax_equal']
        assert memory_layouts and all(contiguous and stride > 0 for contiguous, stride in memory_layouts)
    finally:
        hook.remove()
