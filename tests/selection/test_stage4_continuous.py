import json

import pytest
import torch
from test_selection import tiny_data

from experiments.object_selection.model import SelectionProducer
from language_regularisation.common.provenance import module_hash
from scripts.run_selection_stage3 import acquisition
from scripts.run_selection_stage4_continuous import inner_config, preflight, train_meta


def test_final_only_stage4_preserves_preflight_weights_and_updates_via_meta_gradients(tmp_path):
    _, data = tiny_data()
    cfg = {
        "meta_iterations": 2,
        "meta_learners": 2,
        "meta_updates": 2,
        "meta_batch_size": 2,
        "meta_query_records": 4,
        "meta_checkpoints": [2],
        "inner_lr": 0.001,
        "producer_lr": 0.0002,
        "generator_seed": 0,
    }
    p = SelectionProducer(condition="continuous", slots=4)
    model_cfg = {"slots": 4, "alphabet": 4, "score_normalisation": None}
    z = p(torch.randint(0, 256, (2, 3, 128, 128), dtype=torch.uint8))
    assert z.channel == "continuous" and z.values.shape == (2, 4, 4)
    assert ((z.values != 0) & (z.values != 1)).any()
    before = module_hash(p)
    before_curve = acquisition(
        tmp_path / "before",
        p,
        model_cfg,
        data,
        updates=2,
        checkpoints=[0, 2],
        labels=[2000, 2001],
        seed=0,
        device="cpu",
    )
    assert module_hash(p) == before and all(v.requires_grad for v in p.parameters())
    proof = preflight(tmp_path, p, model_cfg, data, cfg, "cpu")
    assert module_hash(p) == before and proof["optimiser_updates"] == 0
    assert proof["gradients"]["global_gradient_l2"] > 0
    assert len(proof["curve"]) == 2 and all(x["updates"] == 2 for x in proof["curve"])
    result = train_meta(tmp_path, p, model_cfg, data, cfg, "cpu", {})
    assert module_hash(p) != before and result["costs"]["outer_updates"] == 2
    assert result["costs"]["inner_updates"] == 8
    assert all(
        r["flops_include_outer_backward"] and r["producer_update_l2"] > 0 for r in result["logs"]
    )
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    assert saved["condition"] == "continuous"
    assert saved["consumer"] is None and saved["producer_hash"] == module_hash(p)
    assert json.loads((tmp_path / "training.json").read_text())["selected_outer_iteration"] == 2
    after_curve = acquisition(
        tmp_path / "after",
        p,
        model_cfg,
        data,
        updates=2,
        checkpoints=[0, 2],
        labels=[2000, 2001],
        seed=0,
        device="cpu",
    )
    assert [r["initial_consumer_hash"] for r in before_curve] == [
        r["initial_consumer_hash"] for r in after_curve
    ]
    assert all(r["costs"]["consumer_updates"] == 2 for r in after_curve)
    with pytest.raises(ValueError, match="final-only"):
        inner_config({**cfg, "meta_checkpoints": [1, 2]}, "cpu")
