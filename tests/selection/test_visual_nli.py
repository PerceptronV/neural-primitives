from __future__ import annotations

import torch

from experiments.visual_nli.model import Generator, Interpreter
from language_regularisation.common.provenance import module_hash


def test_matched_initial_common_components_and_shared_function():
    models = [Interpreter(m, 3) for m in ("whole", "shared", "slot_specific")]
    assert len({module_hash(m.vision) for m in models}) == 1
    assert len({module_hash(m.score) for m in models}) == 1
    torch.manual_seed(1)
    v = torch.randn(8, 7, 64)
    q = torch.randn(8, 4, 16).softmax(-1)
    a = models[1].from_features(v, q)
    b = models[2].from_features(v, q)
    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
    assert module_hash(Generator(3)) == module_hash(Generator(3))


def test_shared_semantics_commute_and_have_valid_trace():
    m = Interpreter("shared", 2)
    v = torch.randn(3, 7, 64)
    q = torch.randn(3, 4, 16).softmax(-1)
    logits, trace = m.from_features(v, q, trace=True)
    torch.testing.assert_close(logits, m.from_features(v, q[:, [2, 0, 3, 1]]))
    torch.testing.assert_close(trace[:, -1], logits.softmax(-1))
    torch.testing.assert_close(trace.sum(-1), torch.ones(3, 4))


def test_all_parameters_get_finite_gradient_and_hard_interface():
    torch.set_num_threads(1)
    for mode in ("whole", "shared", "slot_specific"):
        g = Generator(4)
        d = Interpreter(mode, 4)
        goal = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
        cand = torch.randint(0, 256, (2, 7, 3, 32, 32), dtype=torch.uint8)
        q = g(goal, temperature=0.5)
        loss = torch.nn.functional.cross_entropy(d(cand, q), torch.tensor([1, 4]))
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in list(g.parameters()) + list(d.parameters())
        )
        hard = g(goal, temperature=0.5, hard=True)
        assert torch.equal(hard.sum(-1), torch.ones(2, 4))
        assert set(hard.unique().tolist()) <= {0.0, 1.0}
