"""Checkpoint-curve evaluation must be read-only and exclude sealed test-ID."""

import numpy as np
import pytest
from test_selection import tiny_data

from experiments.object_selection.model import SelectionConsumer, SelectionProducer
from language_regularisation.common.provenance import module_hash
from scripts.run_selection_ood_curves import measure


def test_curve_evaluation_preserves_weights_and_complete_trials_and_excludes_test_id(tmp_path):
    _, data = tiny_data()
    p, c = SelectionProducer(), SelectionConsumer()
    before = (module_hash(p), module_hash(c))
    for split in ["val_id", "test_ood"]:
        output = tmp_path / f"{split}.npz"
        report = measure(p, c, data[split], output)
        arr = np.load(output)
        assert len(arr["target"]) == len(data[split])
        assert np.array_equal(arr["target"], [r["target"] for r in data[split].rows])
        for mode in ["identity", "no_code"]:
            assert report[mode]["records"] == len(data[split])
            assert np.array_equal(arr[mode + "_correct"], arr[mode + "_predicted"] == arr["target"])
            assert int(arr[mode + "_correct"].sum()) == report[mode]["correct"]
            assert np.isfinite(arr[mode + "_loss"]).all()
    assert (module_hash(p), module_hash(c)) == before
    for split in ["test_id", "train_fit", "train_outer_query"]:
        with pytest.raises(ValueError, match="val_id"):
            measure(p, c, data[split], tmp_path / f"{split}.npz")
        assert not (tmp_path / f"{split}.npz").exists()
