"""Guards for causal LM adaptation, discrete boundaries and exact token budgets."""

import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.discrete_lm.data import TokenStream, shard
from experiments.discrete_lm.model import CategoricalState, LanguageModel, rotate_tokens
from experiments.discrete_lm.run import lr_at

SPEC = {
    "depth": 2,
    "width": 12,
    "heads": 3,
    "ff_width": 48,
    "continuous_ff_width": 80,
    "alphabet": 4,
    "vocab_size": 23,
    "context": 8,
    "temperature": 1.0,
    "rope_base": 1e6,
}


def test_exact_hard_forward_and_softmax_surrogate():
    torch.manual_seed(91)
    state = CategoricalState(12, 4, 1.0, True).double()
    x = torch.randn(2, 3, 12, dtype=torch.double, requires_grad=True)
    weights = torch.randn(2, 3, 12, 4, dtype=torch.double)
    p = state.probabilities(x)
    expected = torch.autograd.grad((p * weights).sum(), (x, state.to_logits.weight))
    z = state(x)
    assert torch.all((z == 0) | (z == 1))
    assert torch.all(z.sum(-1) == 1)
    assert torch.equal(z.argmax(-1), p.argmax(-1))
    actual = torch.autograd.grad((z * weights).sum(), (x, state.to_logits.weight))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        assert a.norm() > 0


def test_hard_soft_have_identical_parameters():
    torch.manual_seed(7)
    hard = LanguageModel(SPEC, "hard")
    torch.manual_seed(7)
    soft = LanguageModel(SPEC, "soft")
    assert hard.state_dict().keys() == soft.state_dict().keys()
    for k, v in hard.state_dict().items():
        assert torch.equal(v, soft.state_dict()[k])
    assert hard.embedding.weight is not hard.head.weight


@pytest.mark.parametrize("variant", ["hard", "soft", "continuous"])
def test_all_position_predictions_are_causal(variant):
    torch.manual_seed(6)
    model = LanguageModel(SPEC, variant).eval()
    x = torch.randint(23, (2, 8))
    changed = x.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 23
    a, b = model(x), model(changed)
    assert a.shape == (2, 8, 23)
    torch.testing.assert_close(a[:, :4], b[:, :4], rtol=0, atol=0)


def test_rope_rotates_token_positions_not_heads():
    angles = torch.outer(torch.arange(8).float(), torch.tensor([1.0, 0.01]))
    x = torch.ones(2, 3, 8, 4)
    y = rotate_tokens(x, angles.cos(), angles.sin())
    assert torch.equal(y[:, 0], y[:, 1])
    assert not torch.equal(y[:, :, 0], y[:, :, 1])
    assert torch.equal(y[:, :, 0], x[:, :, 0])


@pytest.mark.parametrize("index", [0, 1])
def test_no_continuous_bypass_at_each_boundary(index):
    model = LanguageModel(SPEC, "hard").eval()
    x = torch.randint(23, (2, 8))

    def constant(_module, _input, output):
        return F.one_hot(torch.zeros(output.shape[:-1], dtype=torch.long), 4).to(output)

    handle = model.boundaries[index].state.register_forward_hook(constant)
    try:
        assert torch.equal(model(x), model((x + 1) % 23))
    finally:
        handle.remove()


def write_shard(path, values):
    header = np.zeros(256, dtype="<i4")
    header[:3] = [20240520, 1, len(values)]
    with path.open("wb") as f:
        header.tofile(f)
        np.asarray(values, dtype="<u2").tofile(f)


def test_stream_crosses_shards_without_skipping_and_masks_final_remainder(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    write_shard(a, range(6))
    write_shard(b, range(6, 13))
    stream = TokenStream([a, b])
    x, y = stream.batch(3, 7, 2, 4)
    assert x.flatten()[:7].tolist() == list(range(3, 10))
    assert y.flatten().tolist() == [4, 5, 6, 7, 8, 9, 10, -100]
    _, y2 = stream.batch(10, 2, 2, 4)
    assert y2.flatten()[:2].tolist() == [11, 12]
    with pytest.raises(ValueError, match="exhausted"):
        stream.read(12, 2)
    with a.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="Truncated"):
        shard(a)


def test_masked_loss_and_accumulation_preserve_exact_target_weight():
    torch.manual_seed(17)
    model = LanguageModel(SPEC, "soft").double()
    x = torch.randint(23, (3, 8))
    y = torch.randint(23, (3, 8))
    y[-1, 3:] = -100
    n = int((y != -100).sum())
    loss = model(x, y) / n
    expected = torch.autograd.grad(loss, model.head.weight)[0]
    pieces = sum(model(x[i : i + 1], y[i : i + 1]) / n for i in range(3))
    actual = torch.autograd.grad(pieces, model.head.weight)[0]
    torch.testing.assert_close(pieces, loss)
    torch.testing.assert_close(actual, expected)


def test_pilot_schedule_and_full_parameter_accounting():
    from pathlib import Path

    cfg = json.loads(Path("configs/discrete_lm/pilot_300m.json").read_text())
    total = 573
    assert lr_at(40, total, cfg) == cfg["lr"]
    assert lr_at(total, total, cfg) == pytest.approx(cfg["min_lr"])
    assert lr_at(1, total, cfg) > 0
    with pytest.raises(ValueError):
        lr_at(1, 3, cfg)
    # Count without allocating model weights, to catch hidden projections/tying.
    with torch.device("meta"):
        models = [LanguageModel(cfg["model"], kind) for kind in ("hard", "soft", "continuous")]
    counts = [sum(p.numel() for p in m.parameters()) for m in models]
    assert counts[:2] == [122153920, 122153920]
    assert counts[2] == 122148544
    assert abs(counts[2] / counts[0] - 1) < 0.0001
