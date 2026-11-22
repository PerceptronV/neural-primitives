import json
from pathlib import Path

import torch

from experiments.brainfuck_nli.halted import (
    BOS,
    EOS,
    HaltedInterpreter,
    capped_loss,
    decoder_examples,
)


def small_model():
    cfg = json.loads(Path("configs/brainfuck_nli/halted_byte_pilot.json").read_text())
    cfg.update(steps=2, output_limit=3)
    return HaltedInterpreter(cfg).eval()


def test_expected_loss_and_halting_gradient():
    errors = torch.tensor([[4.0, 1.0, 2.0]])
    logits = torch.zeros_like(errors, requires_grad=True)
    loss, nll, steps = capped_loss(errors, logits, 0.1)
    torch.testing.assert_close(nll, torch.tensor([2.75]))
    torch.testing.assert_close(steps, torch.tensor([1.75]))
    (grad,) = torch.autograd.grad(loss, logits)
    torch.testing.assert_close(grad, torch.tensor([[0.5875, -0.1375, 0.0]]))


def test_teacher_forcing_eos_real_zero_and_causality():
    x, y, lens = decoder_examples(torch.tensor([[1, 256, 0], [0, 0, 0]]))
    assert y.tolist() == [[0, 255, EOS], [EOS, -100, -100]]
    assert x.tolist()[0] == [BOS, 0, 255] and lens.tolist() == [3, 1]
    m = small_model()
    state = torch.randn(2, 64, 128)
    with torch.no_grad():
        old = m.decode(state, x)
        x[:, 2] = 17
        torch.testing.assert_close(old[:, :2], m.decode(state, x)[:, :2])


def test_read_only_after_halt_and_real_eos():
    m = small_model()
    inputs = torch.ones(1, 4, 3, dtype=torch.long)
    seen = []
    hook = m.head.register_forward_hook(lambda *args: seen.append(1))
    with torch.no_grad():
        m.halt.bias.fill_(-100.0)
        assert m.predict(inputs, inputs) == ([[]] * 4, [0] * 4, [False] * 4)
        assert not seen
        m.halt.bias.fill_(100.0)
        m.head.weight.zero_()
        m.head.bias.zero_()
        m.head.bias[0] = 1
        assert m.predict(inputs, inputs) == ([[0] * 3] * 4, [1] * 4, [False] * 4)
        m.head.bias[EOS] = 2
        assert m.predict(inputs, inputs) == ([[]] * 4, [1] * 4, [True] * 4)
    hook.remove()
