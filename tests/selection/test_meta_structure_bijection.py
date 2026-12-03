from itertools import product

import numpy as np
import pytest

from experiments.object_selection.teachability import collision_report
from scripts.meta_structure_bijection import message_permutation, relabel


def test_whole_message_permutation_preserves_every_code_and_sentinel():
    all_codes = np.array(list(product(range(4), repeat=4)))
    codes = np.concatenate([all_codes, np.full((2, 4), -1)])
    permutation = message_permutation(2026120321)
    mapped = relabel(codes, permutation)
    assert len(np.unique(mapped[:-2], axis=0)) == 256
    assert np.array_equal(relabel(mapped, np.argsort(permutation)), codes)
    assert np.array_equal(mapped[-2:], codes[-2:])
    with pytest.raises(ValueError, match="Mixed"):
        relabel(np.array([[0, 1, -1, 3]]), permutation)
    with pytest.raises(ValueError, match="bijection"):
        relabel(codes, np.zeros(256, dtype=int))


def test_nonzero_same_board_collision_bound_survives_relabelling():
    codes = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 2, 3, 0]])
    rows = [
        {"goal": 0, "candidates": [10, 11, 12], "target": 0},
        {"goal": 1, "candidates": [10, 11, 12], "target": 1},
        {"goal": 2, "candidates": [10, 11, 12], "target": 2},
    ]
    before = collision_report(rows, codes)
    after = collision_report(rows, relabel(codes, message_permutation(2026120321)))
    assert before["unavoidable_errors"] == 1
    for key in ["records", "unique_codes", "conflict_groups", "unavoidable_errors", "ceiling"]:
        assert before[key] == after[key]


def test_guard_upgrade_rejects_any_scientific_worker_change():
    from scripts.meta_structure_bijection import assert_only_binding_guard_changed

    before = "def check_binding(x):\n    return x\n\ndef worker(x):\n    return x + 1\n"
    guard_only = before.replace("return x\n", "assert x > 0\n    return x\n")
    assert_only_binding_guard_changed(before, guard_only)
    with pytest.raises(RuntimeError, match="Scientific worker changed"):
        assert_only_binding_guard_changed(before, guard_only.replace("x + 1", "x + 2"))
