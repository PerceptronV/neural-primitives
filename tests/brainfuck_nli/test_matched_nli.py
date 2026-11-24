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


def test_missing_length_generator_cannot_read_masked_or_absent_instructions():
    import torch

    from experiments.matched_nli.missing_length import Generator

    torch.manual_seed(97)
    model = Generator(width=16).eval()
    lens = torch.full((2, 17), -1, dtype=torch.long)
    lens[:, 2:4] = 3
    modes = torch.zeros_like(lens)
    cmd = torch.zeros(2, 17, 32, 3, dtype=torch.long)
    cmd[:, 2, :3, 2] = torch.tensor([9, 4, 81])
    query = torch.tensor([3, 3])
    with torch.no_grad():
        before = model(lens, modes, cmd, query)
        cmd[:, 3] = torch.tensor([4, 5, 88])
        cmd[:, 5] = torch.tensor([5, 7, 29])
        modes[:, 3] = 1
        lens[:, 3] = 9
        after = model(lens, modes, cmd, query)
    for a, b in zip(before, after):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_disjoint_replication_excludes_entire_primary_programs():
    import numpy as np

    from experiments.matched_nli.support_pool import select_programs

    ids = np.repeat(np.arange(375), 2)
    first = select_programs(ids, 128, 490008, False)
    second = select_programs(ids, 128, 971063, True)
    assert len(set(second)) == 128 and set(first).isdisjoint(second)


def test_compacted_addresses_preserve_order_and_empty_rows():

    from experiments.matched_nli.conditional import backwards, compress, padded

    x = padded([[], [9, 2, 4, 7]])
    filtered, length = compress(x, (x < 256) & (x % 2 == 0))
    assert length.tolist() == [0, 2]
    assert (filtered[0] == 256).all() and filtered[1, :2].tolist() == [2, 4]
    assert backwards(filtered, length)[1, :3].tolist() == [4, 2, 256]


def test_length_transfer_checks_held_back_differences_and_wrap():
    from experiments.matched_nli.boundary import extrapolate

    assert extrapolate([99, 1, 3, 5, 7], 1, 100) == (97, 1)
    assert extrapolate([1, 4, 9, 16, 25], 1) == (0, 2)
    assert extrapolate([1, 4, 9, 16, 26], 1) is None


def test_complete_evaluator_only_passes_other_labels_to_predictor(tmp_path, monkeypatch):
    import json

    import numpy as np

    from experiments.matched_nli import evaluate
    from experiments.matched_nli.data import pack

    pool = tmp_path / "pool"
    data = tmp_path / "data"
    out = tmp_path / "out"
    pool.mkdir()
    data.mkdir()
    quartet = np.array([[pack([j]), pack([100 + j])] for j in range(4)])
    extra = np.array([[pack([8]), pack([108])]])
    for domain in ("brainfuck", "mlmp"):
        np.save(data / f"{domain}-dev.npy", quartet[None])
        np.save(data / f"{domain}-dev-ids.npy", [7])
        np.save(pool / (domain + ".npy"), extra[None])
        (pool / (domain + ".json")).write_text(json.dumps([{"task": 7, "accepted": 1}]))
    calls = []

    class Spy:
        def __init__(self, root, device):
            pass

        def predict(self, support, query, cache):
            q = int(query[0])
            assert set(support[:, 1, 0]) == {100 + j for j in range(4) if j != q} | {108}
            calls.append(q)
            return [100 + q], "spy"

    monkeypatch.setattr(evaluate, "Learner", Spy)
    evaluate.evaluate(tmp_path, pool, out, 4, "cpu")
    assert calls == [0, 1, 2, 3] * 2


def test_partition_merge_enforces_both_episodes_and_each_fold(tmp_path):
    import json

    import numpy as np
    import pytest

    from experiments.matched_nli.data import pack
    from experiments.matched_nli.partition import merge

    data = tmp_path / "data"
    data.mkdir()
    out = tmp_path / "run"
    shard = out / "shard-0"
    shard.mkdir(parents=True)
    (shard / "binding.json").write_text(json.dumps({"shard": 0, "shards": 1, "partition": "dev"}))
    (shard / "done.json").write_text('{"shard":0}')
    (out / "shard-0.log").write_text("worker output")
    rows = []
    for e in range(2):
        for q in range(4):
            rows.append(
                {
                    "task": 7,
                    "episode": e,
                    "fold": q,
                    "expected": [4 * e + q],
                    "predicted": [4 * e + q],
                    "seen_input": False,
                }
            )
    for dom in ("brainfuck", "mlmp"):
        np.save(data / f"{dom}-dev-ids.npy", [7, 7])
        np.save(
            data / f"{dom}-dev.npy",
            np.array([[[pack([q]), pack([4 * e + q])] for q in range(4)] for e in range(2)]),
        )
        (shard / (dom + ".jsonl")).write_text("\n".join(json.dumps(r) for r in rows))
    p = shard / "mlmp.jsonl"
    full = p.read_text()
    p.write_text("\n".join(full.splitlines()[:-1]))
    with pytest.raises(ValueError, match="Missing queries"):
        merge(tmp_path, out)
    p.write_text(full)
    merge(tmp_path, out)
    summary = json.loads((out / "summary.json").read_text())["domains"]
    assert all(v["counts"]["all"] == {"exact": 8, "total": 8} for v in summary.values())
