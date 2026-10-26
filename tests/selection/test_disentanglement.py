import itertools

import numpy as np

from scripts.analyse_selection_disentanglement import (
    apply_probes,
    binary_pair_alignment,
    binary_pair_probes,
    describe,
    fit_probes,
)


def test_exact_and_invertibly_entangled_codes_are_distinguished():
    factors = np.array(list(itertools.product(range(4), repeat=3)))
    exact = np.c_[factors, np.zeros(len(factors), dtype=int)]
    report = describe(exact, factors)
    m = np.array(
        [r["fraction_factor_entropy"] for r in report["slot_factor_associations"]]
    ).reshape(4, 3)
    np.testing.assert_allclose(m, np.r_[np.eye(3), np.zeros((1, 3))], atol=1e-12)
    assert report["full_message_category_recovery_ceiling"] == 1
    entangled = np.c_[
        (factors[:, 0] + factors[:, 1]) % 4, (factors[:, 1] + factors[:, 2]) % 4, factors[:, 2]
    ]
    mixed = describe(entangled, factors)
    assert mixed["unique_codes"] == 64 and mixed["full_message_category_recovery_ceiling"] == 1
    assert mixed["slot_factor_associations"][0]["mi_bits"] == 0
    collapsed = describe(np.zeros_like(exact), factors)
    assert collapsed["full_message_category_recovery_ceiling"] == 1 / 64


def test_factor_probes_fit_on_training_only_and_count_unknown_codes_as_errors():
    f = np.array(list(itertools.product(range(4), repeat=3)))
    train = f[~((f[:, 0] >= 2) & (f[:, 1] >= 2) & (f[:, 2] >= 2))]
    test = f[(f[:, 0] >= 2) & (f[:, 1] >= 2) & (f[:, 2] >= 2)]
    fitted = fit_probes(train, train, 4)
    result, pred = apply_probes(test, test, 4, fitted)
    assert result["linear_all_factors_accuracy"] == 1
    np.testing.assert_array_equal(pred, test)
    assert result["whole_code_lookup_coverage"] == 0
    assert all(x == 0 for x in result["whole_code_lookup_accuracy_unknown_is_error"].values())


def test_eight_symbol_latents_keep_four_valued_object_factor_targets():
    factors = np.array(list(itertools.product(range(4), repeat=3)))
    codes = np.c_[factors + 4, factors, np.full((len(factors), 2), 7)]
    assert codes.shape == (64, 8) and codes.max() == 7
    train = np.any(factors < 2, axis=1)
    fitted = fit_probes(codes[train], factors[train], 8)
    report, prediction = apply_probes(codes[~train], factors[~train], 8, fitted)
    assert report["linear_all_factors_accuracy"] == 1
    np.testing.assert_array_equal(prediction, factors[~train])


def test_binary_disentanglement_uses_disjoint_bit_pairs_and_fit_only_mappings():
    factors = np.array(list(itertools.product(range(4), repeat=3)))
    codes = np.c_[
        np.stack([factors // 2, factors % 2], axis=2).reshape(64, 6), np.zeros((64, 2), dtype=int)
    ]
    measured = binary_pair_alignment(codes, factors)
    assert measured["mean_factor_entropy_fraction"] == 1
    assert [r["slots"] for r in measured["best_disjoint_assignment"]] == [[1, 2], [3, 4], [5, 6]]
    train = np.any(factors < 2, axis=1)
    probes = binary_pair_probes(
        codes[train], factors[train], {"ood": (codes[~train], factors[~train])}
    )
    assert probes["evaluations"]["ood"]["all_factors_accuracy"] == 1
    collapsed = binary_pair_alignment(np.zeros_like(codes), factors)
    assert collapsed["mean_factor_entropy_fraction"] == 0
