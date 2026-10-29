"""Grid3 analysis must use its own labels, holdout and complete allocation."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.object_selection.ontology import grid3_definition, selection_categories
from scripts.analyse_selection_disentanglement import (
    apply_probes,
    fit_probes,
    ontology_layout,
)
from scripts.evaluate_selection_longer_ood import verify_ood_records


def test_grid3_layout_and_legacy_layout_remain_distinct():
    names, held_out, key = ontology_layout({"ontology": grid3_definition()})
    assert names == [
        ["red", "green", "blue"],
        ["small", "medium", "large"],
        ["sphere", "tetrahedron", "cube"],
    ]
    assert held_out == {(2, 2, 2), (2, 2, 1), (1, 2, 2), (2, 1, 2)}
    assert key == "balanced_all27"
    old_names, old_ood, old_key = ontology_layout({})
    assert old_names[0] == ["red", "blue", "yellow", "green"]
    assert len(old_ood) == 8 and old_key == "balanced_all64"


def test_three_level_probes_fit_id_only_without_a_phantom_fourth_class():
    factors = np.array(list(itertools.product(range(3), repeat=3)))
    train = {c.tuple for c in selection_categories("train", grid3_definition())}
    mask = np.array([tuple(f) in train for f in factors])
    codes = factors + 4
    fitted = fit_probes(codes[mask], factors[mask], 8, factor_levels=3)
    assert fitted[0].shape[1] == 9
    report, predictions = apply_probes(codes[~mask], factors[~mask], 8, fitted)
    np.testing.assert_array_equal(predictions, factors[~mask])
    assert report["whole_code_lookup_coverage"] == 0


def test_ood_evaluator_rejects_missing_records_and_wrong_category_labels():
    ontology = grid3_definition()
    rows = [
        {"id": f"test_ood/{c.identifier}/{i}", "task": c.identifier}
        for c in selection_categories("ood", ontology)
        for i in range(2)
    ]
    manifest = {"ontology": ontology, "splits": {"test_ood": rows}}
    records = SimpleNamespace(
        partition="test_ood", record_ids=[r["id"] for r in rows], task_ids=[r["task"] for r in rows]
    )
    assert set(verify_ood_records(records, manifest).values()) == {2}
    records.record_ids = records.record_ids[:-1]
    with pytest.raises(ValueError, match="complete declared"):
        verify_ood_records(records, manifest)
    records.record_ids = [r["id"] for r in rows]
    records.task_ids[0] = "c0s0h0"
    with pytest.raises(ValueError, match="OOD categories"):
        verify_ood_records(records, manifest)
