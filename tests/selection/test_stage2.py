import json

import numpy as np
import torch
from test_selection import tiny_data

from experiments.object_selection.model import SelectionProducer
from language_regularisation.common.provenance import module_hash
from scripts.run_selection_stage2 import checkpoint_steps, measure


def test_stage2_freezes_producer_and_retains_replayable_fresh_decoders(tmp_path):
    _, data = tiny_data()
    p = SelectionProducer(slots=4, score_normalisation="slot_layernorm")
    before = module_hash(p)
    cfg = {
        "generator_seed": 0,
        "acquisition_updates": 2,
        "acquisition_checkpoints": [0, 2],
        "batch_size": 2,
        "learning_rate": 0.001,
    }
    model_cfg = {"slots": 4, "alphabet": 4}
    report = measure(tmp_path, p, model_cfg, data, cfg, 2000, "cpu", {"test": True})
    assert module_hash(p) == before and all(t.grad is None for t in p.parameters())
    assert report["costs"]["consumer_updates"] == 2
    assert report["curve"][0]["consumer_hash"] == report["initial_consumer_hash"]
    assert report["curve"][-1]["consumer_hash"] != report["initial_consumer_hash"]
    for row in report["curve"]:
        step = row["updates"]
        trials = np.load(tmp_path / f"step-{step}-trials.npz")
        assert np.array_equal(trials["target"], data["val_id"].target.numpy())
        saved = torch.load(tmp_path / f"decoder-step-{step}.pt", weights_only=False)
        assert saved["producer_hash"] == before
        assert saved["consumer_hash"] == row["consumer_hash"]
    assert json.loads((tmp_path / "evaluation-records.json").read_text()) == list(
        data["val_id"].record_ids
    )
    steps, ages = checkpoint_steps(2048, [0, 1, 8, 32, 128, 512, 1024, 2048])
    assert len(ages) == 11 and ages["0"] == 0 and ages["100"] == 2048
    assert set(ages.values()).issubset(steps)
