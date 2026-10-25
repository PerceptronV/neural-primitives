import json

import pytest
import torch
from test_selection import tiny_data

from experiments.object_selection.model import SelectionProducer
from language_regularisation.common.provenance import module_hash
from scripts.run_selection_stage4 import inner_config, preflight, train_meta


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
    p = SelectionProducer(slots=4, score_normalisation="slot_layernorm")
    model_cfg = {"slots": 4, "alphabet": 4, "score_normalisation": "slot_layernorm"}
    before = module_hash(p)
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
    assert saved["consumer"] is None and saved["producer_hash"] == module_hash(p)
    assert json.loads((tmp_path / "training.json").read_text())["selected_outer_iteration"] == 2
    with pytest.raises(ValueError, match="final-only"):
        inner_config({**cfg, "meta_checkpoints": [1, 2]}, "cpu")
