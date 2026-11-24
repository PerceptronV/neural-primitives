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


def test_neural_rotation_support_scoring_equals_recurrent_query_execution():
    from torch.nn.functional import normalize

    from experiments.matched_nli.rotation import Transducer, angle, step

    torch.manual_seed(409)
    net = Transducer(6)
    words = torch.randint(6, (8, 16))
    arguments = torch.randint(257, (8, 16))
    modes = torch.arange(8) % 2
    first = torch.arange(8)
    h = normalize(net.initial[modes, first], dim=-1)
    phases = angle(h)
    for token, value in zip(words.T, arguments.T):
        gate = normalize(net.transition[modes, token, value], dim=-1)
        h = step(h, gate)
        phases = phases + angle(gate)
    torch.testing.assert_close(
        (angle(h) - phases + 0.5).remainder(1) - 0.5, torch.zeros_like(phases), atol=1e-6, rtol=0
    )
    logits = (normalize(net.readout[modes], dim=-1) * h[:, None]).sum(-1)
    logits[modes == 0, 100:] = -torch.inf
    assert torch.equal(net.execute(modes, first, words, arguments), logits.argmax(-1))


def test_modular_instruction_coefficients_preserve_composite_ring_constraints():
    import numpy as np

    from experiments.matched_nli.support_scale import coefficients

    a = np.array([[1, 4, 8], [1, 5, 8], [1, 4, 9], [1, 6, 11]])
    weights = np.array([[99, 1], [79, 17], [41, 111]])
    for ring in (100, 256):
        labels = a @ weights % ring
        result = coefficients(a, labels, ring)
        np.testing.assert_array_equal(result, weights % ring)
        labels[-1, 0] = (labels[-1, 0] + 1) % ring
        assert coefficients(a, labels, ring) is None


def test_extra_native_supports_exclude_each_original_query_and_duplicates():
    import numpy as np

    from experiments.matched_nli.data import pack
    from experiments.matched_nli.support_pool import extend

    x = np.arange(16, dtype=np.uint8)
    original = np.array([[pack(x + j), pack([j])] for j in range(4)])
    _, extra, count, _ = extend(("brainfuck", 4, {"term": []}, 0, original, 16))
    assert count == 16
    keys = {tuple(row[0]) for row in extra}
    assert len(keys) == 16
    assert keys.isdisjoint(tuple(row[0]) for row in original)
