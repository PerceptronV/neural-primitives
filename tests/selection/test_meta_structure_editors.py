from itertools import product

import numpy as np

from scripts.meta_structure_frozen import apply_rule, entropy, fit_rule


def test_richer_editors_transfer_factorised_codes_to_new_contexts():
    even = [x for x in product(range(4), repeat=2) if sum(x) % 2 == 0]
    odd = [x for x in product(range(4), repeat=2) if sum(x) % 2]
    ss = [np.tile([0, *x, 0], (24, 1)) for x in even]
    tt = [np.tile([1, *x, 0], (24, 1)) for x in even]
    test = np.array([[0, *x, 0] for x in odd])
    expected = test.copy()
    expected[:, 0] = 1
    for kind in ("overwrite_hamming", "symbol_lookup", "slot_permutation", "ridge_linear"):
        model = fit_rule(kind, ss, tt)
        assert np.array_equal(apply_rule(model, test), expected), kind
    memory = fit_rule("whole_code_lookup", ss, tt)
    assert np.array_equal(apply_rule(memory, test), test)


def test_permutation_editor_remains_bijective_and_noise_entropy():
    rng = np.random.default_rng(8)
    ss = [rng.integers(0, 4, (24, 4)) for _ in range(8)]
    tt = [(s + 1) % 4 for s in ss]
    model = fit_rule("slot_permutation", ss, tt)
    assert all(sorted(r) == list(range(4)) for r in model["table"])
    assert entropy(np.full(4, 0.25)) == 2
    assert entropy(np.array([1, 0, 0, 0])) == 0
