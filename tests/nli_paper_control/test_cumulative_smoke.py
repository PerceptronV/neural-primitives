from importlib import import_module
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F


@pytest.fixture
def protocol(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return import_module("nli_cumulative_smoke")


def fresh(factory, *args, **kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(713)
        return factory(*args, **kwargs).eval()


def test_first_stage_conditions_the_first_attention_on_the_current_instruction(protocol):
    local = fresh(protocol.PilotModel, "local", protocol.UPSTREAM)
    first = fresh(protocol.CumulativeModel, 0)
    x = torch.arange(10).expand(2, -1)
    program = F.one_hot(torch.tensor([[3], [7]]), 32).float()
    for model in (local, first):
        d = model.consumer
        seen = []
        handle = d.transition[0].attention.register_forward_pre_hook(
            lambda module, args: seen.append(args[0].detach().clone())
        )
        try:
            with torch.no_grad():
                model.interpret(x, program, None)
        finally:
            handle.remove()
        assert len(seen) == 1
        base = d.positions(d.embedding[x + 1])
        if model is local:
            assert d.transition[0].cross is not None
            torch.testing.assert_close(seen[0], base)
        else:
            assert d.transition[0].cross is None
            torch.testing.assert_close(seen[0], base + d.control(program)[:, 0, None])
            assert not torch.equal(seen[0][0], seen[0][1])
        skips = F.one_hot(torch.zeros(2, 4, dtype=torch.long), 32).float()
        assert torch.equal(model.interpret(x, skips, None).argmax(-1), x)


def test_second_stage_moves_normalisation_from_scores_to_pooled_features(protocol):
    first, second = [fresh(protocol.CumulativeModel, stage) for stage in (0, 1)]
    e = torch.linspace(-2, 4, 64 * 4).reshape(1, 4, 64)
    head = first.producer.head
    torch.testing.assert_close(head.weight, second.producer.head.weight)
    torch.testing.assert_close(first.logits(e), F.layer_norm(head(e), (32,), eps=1e-4))
    torch.testing.assert_close(second.logits(e), head(F.layer_norm(e, (64,))))
    assert not first.producer.score_norm.elementwise_affine
    assert second.producer.score_norm.elementwise_affine
    assert not torch.allclose(second.logits(e), first.logits(e))


@pytest.mark.parametrize("stage", range(5))
def test_value_embedding_shares_gradients_exactly_from_third_stage(protocol, stage):
    model = fresh(protocol.CumulativeModel, stage)
    g, d = model.producer.embedding.weight, model.consumer.embedding
    assert (g is d) == (stage >= 2)
    assert sum(p is d for p in model.parameters()) == 1
    g.grad = None
    x = torch.arange(10)[None, :]
    program = F.one_hot(torch.tensor([[5]]), 32).float()
    selected = model.interpret(x, program, None)[0, 3, 2]
    selected.backward()
    assert d.grad is not None and d.grad.abs().sum() > 0
    assert (g.grad is not None) == (stage >= 2)


def test_fourth_stage_matches_globally_positioned_prenorm_relu_pair_encoding(protocol):
    model = fresh(protocol.CumulativeModel, 3)
    enc = model.producer.pair_encoder
    ref = fresh(nn.TransformerEncoderLayer, 64, 4, 128, dropout=0.0, activation="relu",
                batch_first=True, norm_first=True)
    ref.load_state_dict(enc.encoder.state_dict())
    x = torch.arange(60).reshape(2, 3, 10) % 10
    y = x.flip(-1)
    position = torch.arange(24, dtype=torch.float32)[:, None]
    freq = 10000 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    angle = position * freq
    sinusoid = torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1)
    assert enc.types is None
    with torch.no_grad():
        features = []
        for support in range(3):
            rows = torch.cat((enc.slots.expand(2, -1, -1), model.producer.embedding(x[:, support] + 1),
                              model.producer.embedding(y[:, support] + 1)), dim=1)
            features.append(ref(rows + sinusoid)[:, :4])
        torch.testing.assert_close(model.encode(x, y), torch.stack(features).mean(0), rtol=3e-5, atol=3e-5)


def test_fifth_stage_applies_only_the_prescribed_initialisation_changes(protocol):
    previous = dict(fresh(protocol.CumulativeModel, 3).named_parameters())
    final = dict(fresh(protocol.CumulativeModel, 4).named_parameters())
    assert previous.keys() == final.keys()
    for name, before in previous.items():
        expected = before
        if name == "consumer.control.embedding":
            expected = before * 50
        elif name.startswith("consumer.transition.0.attention."):
            component, kind = name.split(".")[-2:]
            if kind == "bias":
                expected = torch.zeros_like(before)
            elif component in ("query", "key", "value"):
                expected = before * (1.5 ** 0.5)
        torch.testing.assert_close(final[name], expected, rtol=1e-6, atol=1e-8, msg=name)
