"""Continuous scheduled training must never discretise its channel for diagnostics."""

import copy
import json

import numpy as np
import torch

from experiments.object_selection.continue_training import train_more
from experiments.object_selection.data import SelectionRecords
from experiments.object_selection.estimator_comparison import ContinuousGradientProbe, validate
from experiments.object_selection.model import SelectionConsumer, SelectionProducer
from experiments.object_selection.pair_cover import declare
from experiments.object_selection.run import producer
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash


def test_continuous_training_validation_gradients_and_recovery(tmp_path, monkeypatch):
    m = declare(
        22, (2,) * 5, candidate_count=7, min_fit_labels=0, balance_targets=True, greedy_restarts=1
    )
    bank = torch.randint(0, 256, (len(m["images"]), 3, 32, 32), dtype=torch.uint8)
    pool = SelectionRecords(bank, m["splits"]["train_fit"][:14], "train_fit")
    val = SelectionRecords(bank, m["splits"]["val_id"][:14], "val_id")
    p, c = SelectionProducer("continuous"), SelectionConsumer("continuous")
    reference_p, reference_c = copy.deepcopy(p), copy.deepcopy(c)
    initial = module_hash(p)
    cfg = {
        "batch_size": 2,
        "learning_rate": 0.001,
        "lr_schedule": {"name": "warmup_cosine", "warmup_updates": 1, "final_ratio": 0.1},
    }
    settings = {
        "additional_updates": 2,
        "seed": 0,
        "save_interval": 1,
        "diagnostic_interval": 1,
        "optimiser_initialisation": "fresh Adam",
    }

    def forbidden_ids(self):
        raise AssertionError("Continuous experiment attempted to invent discrete symbols")

    monkeypatch.setattr(Program, "ids", property(forbidden_ids))
    for name, pp, cc, callback in (
        ("probed", p, c, ContinuousGradientProbe(pool.batch([0, 1]))),
        ("plain", reference_p, reference_c, None),
    ):
        output = tmp_path / name
        output.mkdir()
        train_more(
            pp,
            cc,
            pool,
            cfg,
            settings,
            "cpu",
            output,
            {},
            {"updates": 0},
            diagnostic_callback=callback,
        )
    assert module_hash(p) != initial
    assert module_hash(p) == module_hash(reference_p)
    assert module_hash(c) == module_hash(reference_c)
    output = tmp_path / "probed"
    trace = json.loads((output / "training-code-usage.json").read_text())
    assert all(r["usage"] is None and r["any_distractor_code_collision"] is None for r in trace)
    assert all(r["gradient_diagnostic"]["all_gradients_finite"] for r in trace)
    assert all(r["gradient_diagnostic"]["upstream_code_gradient_l2"] > 0 for r in trace)
    saved = torch.load(output / "recovery.pt", weights_only=False)
    assert all(int(s["step"]) == 2 for s in saved["optimiser"]["state"].values())
    report = validate(p, c, val, output, "cpu")
    assert report["channel"] == "continuous" and report["code_usage"] is None
    trials = np.load(output / "validation-trials.npz")
    assert len(trials["target"]) == len(val)
    batch = val.batch(range(len(val)))
    with torch.no_grad():
        z = p(batch["goal"])
        expected = c(batch["candidates"], z).argmax(-1).numpy()
    assert np.array_equal(trials["identity_predicted"], expected)
    for name in ("identity", "no_code"):
        assert report[name]["correct"] == int(trials[f"{name}_correct"].sum())


def test_matched_channel_initial_weights():
    cfg = {"slots": 3, "alphabet": 4, "score_normalisation": "slot_layernorm"}
    hard = producer("learned", cfg, 0, "cpu")
    continuous = producer("continuous", cfg, 0, "cpu")
    assert module_hash(hard) == module_hash(continuous)
    assert hard.score_normalisation == "slot_layernorm"
    assert continuous.score_normalisation is None
