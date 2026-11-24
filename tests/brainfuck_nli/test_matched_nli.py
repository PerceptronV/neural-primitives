import numpy as np
import torch

from experiments.matched_nli.data import EOS, PAD, WIDTH, pack
from experiments.matched_nli.model import MatchedNLI, objective
from experiments.matched_nli.train import arrange


def test_exactly_the_same_generator_excludes_query_and_preserves_zero():
    # Change both query input and its label. Support tensors and emitted instructions
    # must agree even for a query with a different length and a zero byte.
    a = np.stack([np.stack([pack([i]), pack([0, i])]) for i in range(4)])[None]
    x, y, q, t = arrange(a, np.array([1]), "cpu")
    a[0, 1] = [pack([]), pack([255, 0, 7])]
    sx, sy, newq, newt = arrange(a, np.array([1]), "cpu")
    assert torch.equal(x, sx) and torch.equal(y, sy)
    assert not torch.equal(q, newq) and not torch.equal(t, newt)
    model = MatchedNLI(width=16, heads=2, slots=3, vocab=8).eval()
    before = model.generator(x, y, True)
    assert torch.equal(before, model.generator(sx, sy, True))
    assert torch.all(before.eq(0) | before.eq(1))
    out = model.interpreter(before, newq)
    assert out.shape == (1, WIDTH, 257) and torch.isfinite(out).all()


def test_loss_counts_eos_and_ignores_only_padding():
    targets = torch.tensor([[0, 255, EOS, PAD], [EOS, PAD, PAD, PAD]])
    probs = torch.randn(2, 4, 257).log_softmax(-1).requires_grad_()
    actual = objective(probs, targets)
    expected = -(probs[0, 0, 0] + probs[0, 1, 255] + probs[0, 2, EOS]) / 6 - probs[1, 0, EOS] / 2
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert probs.grad[1, 1:].abs().sum() == 0
