import itertools
import json
from pathlib import Path

import pytest
import torch

from experiments.brainfuck_nli.data import InputBytes, batch
from experiments.brainfuck_nli.model import NeuralInterpreter, stream_loss
from experiments.self_play.executor import Brainfuck


@pytest.mark.parametrize("target", [[], [0], [1, 1], [0, 1, 0]])
def test_alignment_and_both_gradients_against_enumeration(target):
    torch.manual_seed(301)
    logits = torch.randn(1, 3, 3, dtype=torch.float64, requires_grad=True)
    halts = torch.randn(1, 3, dtype=torch.float64, requires_grad=True)
    q, h = logits.softmax(-1)[0], halts.sigmoid()[0]
    loss, _, _ = stream_loss(
        logits, halts, torch.tensor([target], dtype=torch.long), torch.tensor([len(target)]), 0.01
    )
    prob = expected = 0.0
    reach = 1.0
    for t in range(1, 4):
        expected += reach
        for seq in itertools.product(range(3), repeat=t):
            if [a for a in seq if a != 2] == target:
                prob = (
                    prob
                    + reach * h[t - 1] * torch.stack([q[i, a] for i, a in enumerate(seq)]).prod()
                )
        reach = reach * (1 - h[t - 1])
    ref = -prob.log() + 0.01 * expected
    torch.testing.assert_close(loss, ref)
    for actual, wanted in zip(
        torch.autograd.grad(loss, (logits, halts)), torch.autograd.grad(ref, (logits, halts))
    ):
        torch.testing.assert_close(actual, wanted)


def test_supplied_input_and_real_zero():
    result = Brainfuck().execute(b",.,.,.", InputBytes([0, 255]), 8)
    assert result.emitted == 3 and result.output[:3].tolist() == [0, 255, 0]


def test_query_target_is_excluded():
    cfg = json.loads(Path("configs/brainfuck_nli/pilot.json").read_text())
    cfg.update(batch=1, steps=2)
    x, y, _ = batch(cfg, "validation", 0, "cpu")
    model = NeuralInterpreter(cfg).eval()
    with torch.no_grad():
        initial = model(x, y)
        changed = y.clone()
        changed[:, 0, :3] = torch.tensor([17, 90, 235])
        other = model(x, changed)
    for a, b in zip(initial, other):
        torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)


def test_stream_bit_order_padding_and_real_zero():
    from experiments.brainfuck_nli.model import stream_targets

    symbols, lengths = stream_targets(torch.tensor([[129 + 1, 1, 0], [0, 0, 0]]), "bit")
    assert lengths.tolist() == [16, 0]
    assert symbols[0, :16].tolist() == [1, 0, 0, 0, 0, 0, 0, 1] + [0] * 8


def test_partial_byte_is_an_incorrect_query(tmp_path, monkeypatch):
    from experiments.brainfuck_nli import run

    # All four streams emit byte 1. The first emits an extra bit, the second times out.
    class Scripted(torch.nn.Module):
        def forward(self, x, y, hard):
            actions = torch.tensor(
                [[0] * 7 + [1, 0], [0] * 7 + [1, 2], [0] * 7 + [1, 2], [0] * 7 + [1, 2]]
            )
            stops = torch.full((4, 9), -1.0)
            stops[0, 8] = stops[2, 7] = stops[3, 8] = 1.0
            return torch.nn.functional.one_hot(actions, 3).float(), stops

    y = torch.full((1, 4, 1), 2)
    monkeypatch.setattr(
        run, "batch", lambda *args: (y, y, [{"source": ".", "execution": [[1, 1]] * 4}])
    )
    scores = run.evaluate(
        Scripted(),
        {"emission_unit": "bit", "validation_tasks": 1, "batch": 1},
        "cpu",
        tmp_path / "predictions",
    )
    assert (scores["correct"], scores["timeouts"], scores["partial_bytes"]) == (2, 1, 1)
