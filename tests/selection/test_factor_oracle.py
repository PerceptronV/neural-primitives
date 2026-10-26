from itertools import product

import pytest
import torch
from test_selection import tiny_data

from experiments.object_selection.model import SelectionAdapter, SelectionConsumer
from language_regularisation.common.provenance import module_hash
from scripts.run_selection_factor_oracle import ShapeColourSizeOracle, evaluate_control, measure


def test_oracle_is_exact_shape_colour_size_and_uses_no_target_or_candidate_labels():
    p = ShapeColourSizeOracle()
    factors = torch.tensor(list(product(range(4), repeat=3)))
    z = p(factors).validate(hard=True)
    assert torch.equal(z.ids, factors[:, [2, 0, 1]])
    assert z.values.shape == (64, 3, 4) and len(set(map(tuple, z.ids.tolist()))) == 64
    assert not list(p.parameters()) and not z.values.requires_grad
    adapter = SelectionAdapter("oracle")
    batch = {"factors": factors, "target": torch.zeros(64), "goal": torch.zeros(64)}
    a = adapter.produce(p, batch)
    b = adapter.produce(p, {**batch, "target": torch.ones(64), "goal": torch.ones(64)})
    assert torch.equal(a.values, b.values)
    c = SelectionConsumer("oracle", slots=3)
    logits = c(torch.randint(0, 256, (64, 2, 3, 32, 32), dtype=torch.uint8), z)
    logits.sum().backward()
    assert any(x.grad is not None for x in c.parameters())
    with pytest.raises(ValueError):
        p(factors.float())
    with pytest.raises(ValueError):
        p(factors + 4)


def test_oracle_decoder_acquisition_and_controls_retain_true_factor_codes(tmp_path):
    _, data = tiny_data()
    p = ShapeColourSizeOracle()
    before = module_hash(p)
    cfg = {
        "generator_seed": 0,
        "slots": 3,
        "alphabet": 4,
        "acquisition_updates": 2,
        "acquisition_checkpoints": [0, 1, 2],
        "batch_size": 2,
        "learning_rate": 0.001,
    }
    result = measure(tmp_path, p, cfg, data, cfg, 2000, "cpu", {})
    assert module_hash(p) == before and result["producer_unchanged"]
    assert result["costs"]["consumer_updates"] == 2
    saved = torch.load(tmp_path / "decoder-step-2.pt", weights_only=False)
    c = SelectionConsumer("oracle", slots=3)
    c.load_state_dict(saved["consumer"])
    assert module_hash(c) != result["initial_consumer_hash"]
    report = evaluate_control(tmp_path / "ood", p, c, data["test_ood"], "cpu")
    assert report["identity"]["records"] == len(data["test_ood"])
    assert module_hash(p) == before
    with pytest.raises(ValueError):
        evaluate_control(tmp_path / "forbidden", p, c, data["test_id"], "cpu")
