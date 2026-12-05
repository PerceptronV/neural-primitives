from importlib import import_module
from pathlib import Path

import torch
from torch.nn import functional as F


def test_factorial_changes_only_layout_norm_order_and_activation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    experiment = import_module("nli_example_encoder_ablation")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(713)
        reference = experiment.ExampleEncoder("000")
        reference_weights = dict(reference.named_parameters())
        for cell in experiment.CELLS:
            torch.manual_seed(713)
            model = experiment.ExampleEncoder(cell)
            weights = dict(model.named_parameters())
            enc = model.producer.pair_encoder
            assert (enc.types is None) == (cell[0] == "1")
            assert enc.encoder.norm_first == (cell[1] == "1")
            assert enc.encoder.activation is (F.relu if cell[2] == "1" else F.gelu)
            removed = {"producer.pair_encoder.types"} if cell[0] == "1" else set()
            assert weights.keys() == reference_weights.keys() - removed
            for name, value in weights.items():
                assert torch.equal(value, reference_weights[name]), (cell, name)


def test_all_three_factors_reproduce_the_cumulative_encoder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    experiment = import_module("nli_example_encoder_ablation")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(884)
        original = experiment.CumulativeModel(3).eval()
        torch.manual_seed(884)
        factorial = experiment.ExampleEncoder("111").eval()
        x = torch.arange(80).reshape(2, 4, 10) % 10
        y = x.roll(-3, dims=-1)
        actual = factorial.encode(x, y)
        expected = original.encode(x, y)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(factorial.logits(actual), original.logits(expected), atol=0, rtol=0)
