import math

import numpy as np

from scripts.meta_structure_bijection import message_permutation, relabel
from scripts.meta_structure_entropy_floor import conditional_entropy_floor


def test_empirical_floor_matches_optimal_probabilities_and_survives_bijection():
    codes = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 2, 3, 0]])
    rows = [
        {"goal": 0, "candidates": [10, 11, 12], "target": 0},
        {"goal": 1, "candidates": [10, 11, 12], "target": 1},
        {"goal": 2, "candidates": [10, 11, 12], "target": 2},
    ]
    floor = conditional_entropy_floor(rows, codes)
    assert math.isclose(floor["nll_floor_nats"], 2 * math.log(2) / 3)
    assert floor["unavoidable_01_errors"] == 1
    optimum = -np.log([0.5, 0.5, 1.0]).mean()
    assert math.isclose(optimum, floor["nll_floor_nats"])
    uniform = -np.log([1 / 3] * 3).mean()
    assert uniform > floor["nll_floor_nats"]
    remapped = conditional_entropy_floor(rows, relabel(codes, message_permutation(2026120321)))
    assert remapped == floor
