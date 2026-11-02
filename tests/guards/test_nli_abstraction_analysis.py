"""Interpretation controls preserve complete messages and independent support episodes."""
from types import SimpleNamespace

import torch

from scripts.analyse_nli_abstractions import development_atlas, hard_program, transform_codes


def test_code_controls_preserve_declared_channel_and_do_not_mutate_source():
    codes = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1], [2, 1, 4, 3]])
    original = codes.clone()
    for mode in ("identity", "no_code", "shuffled", "reverse", "drop_2"):
        changed = transform_codes(codes, mode, seed=91)
        hard_program(changed, 5).validate(hard=True)
        assert changed.shape == codes.shape
    assert torch.equal(codes, original)
    assert not transform_codes(codes, "no_code", seed=91).any()
    assert torch.equal(transform_codes(codes, "reverse", seed=91), codes.flip(1))
    dropped = transform_codes(codes, "drop_2", seed=91)
    assert not dropped[:, 2].any()
    assert torch.equal(dropped[:, [0, 1, 3]], codes[:, [0, 1, 3]])
    shuffled = transform_codes(codes, "shuffled", seed=91)
    assert sorted(map(tuple, shuffled.tolist())) == sorted(map(tuple, codes.tolist()))


def test_atlas_counts_evidence_once_but_retains_every_query_failure():
    ids = [f"e{e}::q{q}" for e in range(2) for q in range(3)]
    records = SimpleNamespace(record_ids=ids)
    codes = torch.tensor([[1, 2, 3, 4]] * 3 + [[4, 3, 2, 1]] * 3)
    rows = [{"record_id": identifier, "operation": "V", "condition": "identity",
             "correct": int(i != 0)} for i, identifier in enumerate(ids)]
    atlas = development_atlas(rows, codes, records)
    assert atlas[0]["episodes"] == 2
    assert atlas[0]["modal_episodes"] == 1
    assert atlas[0]["distinct_codes"] == 2
    assert atlas[0]["correct"] == 5
    assert atlas[0]["queries"] == 6


def test_relaxed_control_keeps_probabilities_and_projection_explicit():
    from scripts.analyse_nli_relaxed import intervene

    values = torch.tensor([[[.1, .2, .7], [.2, .5, .3]], [[.4, .4, .2], [.3, .2, .5]]])
    original = values.clone()
    native = intervene(values, "identity", 9)
    assert native.channel == "relaxed"
    assert torch.equal(native.values, values)
    projected = intervene(values, "hard_projection", 9)
    assert projected.channel == "discrete"
    projected.validate(hard=True)
    assert torch.equal(projected.ids, values.argmax(-1))
    constant = intervene(values, "no_code", 9)
    assert constant.values[..., 0].eq(1).all()
    assert constant.values[..., 1:].eq(0).all()
    assert torch.equal(values, original)
