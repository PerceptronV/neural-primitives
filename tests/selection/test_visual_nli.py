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


def test_sparse_overwrite_matches_exhaustive():
    from itertools import product

    import numpy as np

    from experiments.visual_nli.analysis import exact_overwrite

    rng = np.random.default_rng(137)
    for _ in range(10):
        sources = [rng.integers(0, 3, (7, 3)) for _ in range(3)]
        targets = [rng.integers(0, 3, (6, 3)) for _ in range(3)]
        candidates = sorted(
            product(range(-1, 3), repeat=3), key=lambda r: (sum(v >= 0 for v in r), r)
        )
        scores = []
        for rule in candidates:
            rule = np.array(rule)
            scores.append(
                np.mean(
                    [
                        (np.where(rule >= 0, rule, s)[:, None] == t[None]).all(-1).mean()
                        for s, t in zip(sources, targets)
                    ]
                )
            )
        rule, score = exact_overwrite(sources, targets)
        best = max(scores)
        expected = next(c for c, x in zip(candidates, scores) if abs(x - best) < 1e-12)
        assert tuple(rule) == expected
        assert abs(score - best) < 1e-12


def test_pooled_control_matches_parameters_and_bag_invariance():
    shared = Interpreter("shared", 7)
    pooled = Interpreter("pooled", 7)
    assert set(shared.state_dict()) == set(pooled.state_dict())
    for name, tensor in shared.state_dict().items():
        torch.testing.assert_close(tensor, pooled.state_dict()[name], rtol=0, atol=0)
    visual = torch.randn(3, 7, 64)
    program = torch.softmax(torch.randn(3, 4, 16), -1)
    torch.testing.assert_close(
        pooled.from_features(visual, program),
        pooled.from_features(visual, program[:, [2, 0, 3, 1]]),
        atol=1e-6,
        rtol=1e-6,
    )
    assert not torch.allclose(
        shared.from_features(visual, program), pooled.from_features(visual, program)
    )


def test_hard_forward_exact_values_soft_gradients_and_temperature_rank():
    from experiments.visual_nli.model import hard_forward_channel

    logits = torch.tensor([[[1.0, -0.5, 0.2], [0.3, 0.1, 0.9]]], requires_grad=True)
    noise = torch.tensor([[[0.2, 0.4, -0.1], [0.1, -0.3, 0.2]]])
    weight = torch.tensor([[[2.0, -1.0, 3.0], [0.2, 0.1, -0.7]]])
    winners = []
    for temperature in [8.0, 0.5, 0.1]:
        q = ((logits + noise) / temperature).softmax(-1)
        hard = hard_forward_channel(q)
        expected = torch.nn.functional.one_hot(q.argmax(-1), 3).float()
        torch.testing.assert_close(hard, expected, atol=0, rtol=0)
        actual_grad = torch.autograd.grad((hard * weight).sum(), logits, retain_graph=True)[0]
        soft_grad = torch.autograd.grad((q * weight).sum(), logits, retain_graph=True)[0]
        torch.testing.assert_close(actual_grad, soft_grad, atol=0, rtol=0)
        winners.append(hard.detach())
    assert all(torch.equal(winners[0], w) for w in winners)


def test_diagnostics_never_infer_sealed_pixels_even_for_unused_caches():
    import numpy as np
    import pytest

    from experiments.visual_nli.analysis import encode_all, permitted_diagnostic_indices

    seen_g, seen_d = [], []

    class RecordingGenerator:
        slots = 4
        vocabulary = 16

        def __call__(self, images, *args):
            seen_g.extend(images[:, 0, 0, 0].tolist())
            return torch.nn.functional.one_hot(
                torch.zeros(len(images), 4, dtype=torch.long), 16
            ).float()

    class RecordingInterpreter:
        def vision(self, images):
            seen_d.extend(images[:, 0, 0, 0].tolist())
            return torch.ones(len(images), 64)

    manifest = {
        "images": [
            {"id": s}
            for s in [
                "train_fit/goal/a/0",
                "test_id/goal/a/0",
                "val_id/candidate/a/0",
                "test_id/candidate/a/0",
                "confirmation/goal/a/0",
            ]
        ]
    }
    bank = torch.arange(5).reshape(5, 1, 1, 1)
    codes, features = encode_all(RecordingGenerator(), RecordingInterpreter(), bank, manifest)
    assert seen_g == [0, 4] and seen_d == [2]
    assert np.all(codes[[1, 3]] == -1)
    assert torch.equal(features[[1, 3]], torch.zeros(2, 64))
    with pytest.raises(ValueError, match="Undeclared"):
        permitted_diagnostic_indices({"images": [{"id": "foreign/goal/a/0"}]})


def test_pooled_slot_gradient_identity_and_shared_equal_input_symmetry():
    """D-side symmetry is exact; this does not assert equal gradients through G."""
    from experiments.visual_nli.model import Interpreter

    with torch.random.fork_rng():
        torch.manual_seed(41)
        visual = torch.randn(5, 7, 64, dtype=torch.float64)
        target = torch.tensor([0, 3, 6, 2, 1])
        for mode, equal_slots in [("pooled", False), ("shared", True)]:
            interpreter = Interpreter(mode, 7).double().requires_grad_(False)
            q = torch.randn(5, 4, 16, dtype=torch.float64).softmax(-1)
            if equal_slots:
                q = q[:, :1].expand(-1, 4, -1).clone()
            q.requires_grad_(True)
            loss = torch.nn.functional.cross_entropy(interpreter.from_features(visual, q), target)
            gradient = torch.autograd.grad(loss, q)[0]
            torch.testing.assert_close(
                gradient, gradient[:, :1].expand_as(gradient), atol=1e-12, rtol=1e-12
            )
