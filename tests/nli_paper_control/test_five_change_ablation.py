from importlib import import_module
from itertools import product
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F


@pytest.fixture
def protocol(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return import_module("nli_five_change_ablation")


def same_seed(factory, *args):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47200)
        return factory(*args)


def test_all_off_matches_original_pilot_through_one_stochastic_backward(protocol):
    from nli_cumulative_smoke import UPSTREAM
    from nli_pilot_models import PilotModel

    local = same_seed(PilotModel, "local", UPSTREAM)
    off = same_seed(protocol.model_for, "00000")
    x = torch.arange(100).reshape(2, 5, 10) % 10
    y = x.roll(1, dims=-1)
    outputs = []
    with torch.random.fork_rng(devices=[]):
        for model in (local, off):
            torch.manual_seed(54)
            features = model.encode(x[:, :4], y[:, :4])
            scores = model.logits(features)
            program = F.gumbel_softmax(scores, tau=8.0)
            predictions = model.interpret(x[:, 4], program, 2.0)
            loss = -predictions.gather(-1, y[:, 4, :, None]).sum()
            loss.backward()
            outputs.append((features, scores, predictions))
    for ref, actual in zip(*outputs, strict=True):
        torch.testing.assert_close(ref, actual, rtol=0, atol=0)
    original = dict(local.named_parameters())
    switched = dict(off.named_parameters())
    assert original.keys() == switched.keys()
    for key, ref in original.items():
        torch.testing.assert_close(ref, switched[key], rtol=0, atol=0)
        assert (ref.grad is None) == (switched[key].grad is None), key
        if ref.grad is not None:
            torch.testing.assert_close(ref.grad, switched[key].grad, rtol=0, atol=0)


@torch.no_grad()
def test_five_switches_select_requested_mechanisms_in_every_background(protocol):
    base = same_seed(protocol.model_for, "00000")
    query = torch.arange(10)[None]
    program = F.one_hot(torch.tensor([[4]]), 32).float()
    features = torch.arange(64, dtype=torch.float32)[None, None, :] / 16
    for bits in product("01", repeat=5):
        cell = "".join(bits)
        inject, score, tie, encoder, initial = (b == "1" for b in bits)
        model = same_seed(protocol.model_for, cell).eval()
        g, d = model.producer, model.consumer
        assert (d.embedding is g.embedding.weight) == tie, cell
        assert (g.pair_encoder.types is None) == encoder, cell
        assert g.pair_encoder.positions.table.shape[0] == (24 if encoder else 10), cell
        if encoder:
            assert g.pair_encoder.encoder.norm_first, cell
            assert g.pair_encoder.encoder.activation is F.relu, cell

        expected_scores = (g.head(F.layer_norm(features, (64,))) if score
                           else F.layer_norm(g.head(features), (32,), eps=1e-4))
        assert g.score_norm.elementwise_affine == score, cell
        torch.testing.assert_close(model.logits(features), expected_scores)

        layer = d.transition[0]
        assert (layer.cross is None) == inject, cell
        captured = []
        hook = layer.attention.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
        try:
            model.interpret(query, program, None)
        finally:
            hook.remove()
        position_features = d.positions(d.embedding[query + 1])
        expected_input = position_features + d.control(program) if inject else position_features
        assert len(captured) == 1
        torch.testing.assert_close(captured[0], expected_input)

        torch.testing.assert_close(d.control.embedding, base.consumer.control.embedding * (50 if initial else 1))
        ref = base.consumer.transition[0].attention
        for name in ("query", "key", "value", "output"):
            actual, original = getattr(layer.attention, name), getattr(ref, name)
            scale = 1.5 ** 0.5 if initial and name != "output" else 1
            torch.testing.assert_close(actual.weight, original.weight * scale)
            expected_bias = torch.zeros_like(original.bias) if initial else original.bias
            torch.testing.assert_close(actual.bias, expected_bias)


def test_job_coverage_is_all_subsets_with_shared_seeds(protocol):
    expected = {("".join(bits), seed) for bits in product("01", repeat=5) for seed in (0, 1, 2)}
    retained = {(cell, seed) for cell in protocol.CUMULATIVE for seed in protocol.SEEDS}
    training = protocol.fresh_jobs()
    assert retained.isdisjoint(training)
    assert retained.union(training) == expected
    assert len(training) + len(retained) == len(expected)
    assert protocol.CUMULATIVE == {
        "10000": 0, "11000": 1, "11100": 2, "11110": 3, "11111": 4,
    }
