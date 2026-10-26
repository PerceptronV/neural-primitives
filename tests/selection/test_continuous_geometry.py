"""Distinguish linear factor directions, axis alignment and nonlinear interactions."""

import itertools
import json

import numpy as np
import pytest

from scripts.analyse_selection_continuous_geometry import (
    alignment_rows,
    centroids,
    directed_delta,
    evaluate_edits,
    factorial_decomposition,
    fit_directions,
    geometry,
    ridge_fit,
    ridge_predict,
)


def synthetic():
    factors = np.array(list(itertools.product(range(4), repeat=3)))
    values = np.column_stack([np.eye(4)[factors[:, 0]], factors[:, 1], np.eye(4)[factors[:, 2]]])
    fit = ~((factors >= 2).all(1))
    return values, factors, fit


def test_additive_directions_transfer_to_unseen_combinations():
    z, f, fit = synthetic()
    report, _ = geometry(z[fit], f[fit], z, f)
    assert report["variance_fractions"]["colour+size"] == pytest.approx(0, abs=1e-12)
    assert sum(
        report["variance_fractions"][k] for k in ["colour", "size", "shape"]
    ) == pytest.approx(1)
    for result in report["alignments"].values():
        assert result["mean"] == pytest.approx(1)
    assert report["additive_reconstruction"]["OOD"]["r2"] == pytest.approx(1)
    directions, size = fit_directions(centroids(z[fit], f[fit]))
    means = centroids(z, f)
    assert np.allclose(means[0, 3, 3] + directed_delta(directions, 0, 0, 3), means[3, 3, 3])
    assert np.allclose(means[3, 0, 3] + 3 * size, means[3, 3, 3])


def test_rotation_preserves_consistent_directions_without_axis_alignment():
    z, f, fit = synthetic()
    q, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(9, 9)))
    raw, _ = geometry(z[fit], f[fit], z, f)
    rotated, _ = geometry(z[fit] @ q, f[fit], z @ q, f)
    assert np.array(raw["axis_main_effect_fractions"]).max(1).mean() == pytest.approx(1)
    assert np.array(rotated["axis_main_effect_fractions"]).max(1).mean() < 0.9
    assert rotated["alignments"]["shared_size/all"]["mean"] == pytest.approx(1)
    assert rotated["additive_reconstruction"]["OOD"]["r2"] == pytest.approx(1)


def test_interaction_breaks_additivity_and_common_size_direction():
    z, f, fit = synthetic()
    z[:, 4] = 0
    z[:, :4] += 3 * f[:, 1, None] * np.eye(4)[f[:, 0]]
    report, _ = geometry(z[fit], f[fit], z, f)
    assert report["variance_fractions"]["colour+size"] > 0.1
    assert report["alignments"]["shared_size/all"]["mean"] < 0.8
    assert report["additive_reconstruction"]["OOD"]["r2"] < 0.99


def test_eval_perturbation_changes_alignment_without_refitting_directions():
    z, f, fit = synthetic()
    fit_means = centroids(z[fit], f[fit])
    before, _ = fit_directions(fit_means)
    altered = z.copy()
    altered[~fit] *= -5
    rows = alignment_rows(fit_means, centroids(altered, f))
    assert any(r["cosine"] < 0 for r in rows if r["partition"] == "touches_OOD")
    after, _ = fit_directions(fit_means)
    assert all(np.array_equal(before[k], after[k]) for k in before)
    fitted = ridge_fit(z[fit], f[fit, 1:2].astype(float))
    prediction = ridge_predict(z[~fit], fitted)
    assert np.max(np.abs(prediction[:, 0] - f[~fit, 1])) < 0.001


def test_edit_evaluator_rejects_sealed_test_id():
    class Records:
        partition = "test_id"

    with pytest.raises(ValueError, match="OOD"):
        evaluate_edits(None, Records(), None, None, None, None, "cpu")


def test_factorial_partition_closes_with_three_way_interaction():
    z, f, _ = synthetic()
    z[:, 4] += f[:, 0] * f[:, 1] * f[:, 2]
    parts, _ = factorial_decomposition(centroids(z, f))
    assert parts["colour+size+shape"] > 0
    assert sum(parts.values()) == pytest.approx(1)


def test_geometry_report_is_strict_json_serialisable():
    z, f, fit = synthetic()
    report, _ = geometry(z[fit], f[fit], z, f)
    restored = json.loads(json.dumps(report, allow_nan=False))
    assert len(restored["alignment_rows"]) == 288


def test_colour_conditioned_size_recovers_rotating_size_directions():
    from scripts.analyse_selection_continuous_geometry_controls import conditional_size_directions

    _, f, fit = synthetic()
    z = np.column_stack(
        [np.eye(4)[f[:, 0]], np.eye(4)[f[:, 0]] * f[:, 1, None], np.eye(4)[f[:, 2]]]
    )
    shared, transitions = conditional_size_directions(centroids(z[fit], f[fit]))
    for colour in range(4):
        expected = np.zeros(12)
        expected[4 + colour] = 1
        assert np.allclose(shared[colour], expected)
        assert np.allclose(transitions[colour, 0, 3], 3 * expected)
    assert np.dot(shared[0], shared[1]) == 0
