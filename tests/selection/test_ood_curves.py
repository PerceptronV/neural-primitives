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


def test_first_run_curve_uses_declared_ages_and_no_historical_reference(tmp_path, monkeypatch):
    import shutil

    from experiments.object_selection.continue_training import train_more
    from experiments.object_selection.data import SelectionRecords, digest
    from experiments.object_selection.estimator_comparison import validate
    from experiments.object_selection.run import ROOT, checkpoint, factory, producer
    from language_regularisation.common.provenance import write_json
    from scripts import run_selection_ood_curves as curves

    _, data = tiny_data()
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "complete.json").write_text("{}")
    monkeypatch.setattr(curves, "DATASET", dataset)
    monkeypatch.setattr(curves, "load", lambda *args, **kwargs: data)
    run = tmp_path / "run"
    run.mkdir()
    source = "experiments/object_selection/model.py"
    destination = run / "sources" / source
    destination.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / source, destination)
    binding = {
        "sources": {source: digest(ROOT / source)},
        "dataset_complete_sha256": digest(dataset / "complete.json"),
    }
    cfg = {
        "slots": 4,
        "alphabet": 16,
        "batch_size": 4,
        "learning_rate": 1e-4,
        "joint_updates": 4,
        "snapshot_interval": 2,
        "score_normalisation": "slot_layernorm",
        "lr_schedule": {"name": "warmup_cosine", "warmup_updates": 1, "final_ratio": 0.1},
    }
    write_json(run / "config.json", cfg)
    write_json(run / "request.json", binding)
    p, c = producer("learned", cfg, 0, "cpu"), factory("learned", cfg)()
    pool = SelectionRecords(data["train_fit"].bank, data["train_fit"].rows[:9], "train_fit")
    settings = {
        "additional_updates": 4,
        "seed": 0,
        "save_interval": 1,
        "diagnostic_interval": 2,
        "optimiser_initialisation": "fresh Adam",
    }
    costs = train_more(p, c, pool, cfg, settings, "cpu", run, binding, {"updates": 0})
    report = validate(p, c, data["val_id"], run, "cpu")
    report.update(selected_update=4, costs=costs)
    checkpoint(run / "checkpoint.pt", p, c, cfg, "learned", report, binding)
    write_json(run / "status.json", {"stage": "complete"})
    curves.evaluate_curve(run, tmp_path / "curve", "cpu")
    result = curves.read(tmp_path / "curve/summary.json")
    assert result["fixed_endpoint"] == 4
    assert [r["updates"] for r in result["curve"]] == [2, 4]
    assert result["original_parameters_exactly_reproduced"] is None
    assert result["original_checkpoint_sha256"] is None
    assert result["initial_verification_equal"] is None
    assert result["test_id_evaluated"] is False
    with destination.open("a") as stream:
        stream.write("\n# deliberate snapshot corruption\n")
    with pytest.raises(AssertionError):
        curves.evaluate_curve(run, tmp_path / "corrupted", "cpu")
