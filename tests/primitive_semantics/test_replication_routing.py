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
