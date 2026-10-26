import torch
from test_selection import tiny_data

from experiments.object_selection.model import SelectionProducer
from language_regularisation.common.provenance import module_hash
from scripts.run_selection_stage2_continuous import measure


def test_continuous_decoder_acquisition_preserves_encoder_and_saves_all_ages(tmp_path):
    _, data = tiny_data()
    p = SelectionProducer("continuous", slots=4)
    before = module_hash(p)
    cfg = {
        "generator_seed": 0,
        "slots": 4,
        "alphabet": 4,
        "condition": "continuous",
        "acquisition_updates": 2,
        "acquisition_checkpoints": [0, 1, 2],
        "batch_size": 2,
        "learning_rate": 0.001,
    }
    z = p(data["train_fit"].batch(range(2))["goal"])
    assert z.channel == "continuous" and ((z.values != 0) & (z.values != 1)).any()
    result = measure(tmp_path, p, cfg, data, cfg, 2000, "cpu", {})
    assert module_hash(p) == before and all(v.grad is None for v in p.parameters())
    assert result["costs"]["consumer_updates"] == 2
    saved = torch.load(tmp_path / "decoder-step-2.pt", weights_only=False)
    assert saved["producer_hash"] == before and saved["updates"] == 2
    assert saved["consumer_hash"] != result["initial_consumer_hash"]
    assert saved["model_config"]["condition"] == "continuous"
