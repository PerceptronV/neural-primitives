from itertools import product

import numpy as np
import pytest
import torch

from experiments.object_selection.model import SelectionConsumer
from experiments.object_selection.teachability import (
    build_evaluations,
    cached_logits,
    code_program,
    collision_report,
    fit_edits,
    is_ood,
    rewrite,
    validate_pairs,
)


def manifest():
    images = []
    for split, n in [("train_fit", 24), ("val_id", 8), ("test_ood", 8), ("test_id", 8)]:
        for role in ["goal", "candidate"]:
            for cat in product(range(4), repeat=3):
                if split != "test_ood" and is_ood(cat):
                    continue
                for view in range(n):
                    images.append({"id": f"{split}/{role}/{cat}/{view}", "category": cat})
    return {"images": images}


def test_all_pairs_have_both_targets_and_separate_eval_images():
    m = manifest()
    rows, edits = build_evaluations(m, 42)
    assert len(rows) == 32256 and len(edits) == 2304
    for r in rows:
        ids = [r["goal"], *r["candidates"]]
        assert all(m["images"][i]["id"].split("/")[0] in ("val_id", "test_ood") for i in ids)
        assert (
            m["images"][r["goal"]]["category"]
            == m["images"][r["candidates"][r["target"]]]["category"]
        )
    with pytest.raises(ValueError):
        validate_pairs(rows[:-1])
    assert all(sum(r["context"]) % 2 == 1 for r in edits)


def test_collision_bound_requires_same_board_and_code():
    a = {"candidates": [1, 2, 3], "goal": 0, "target": 0}
    b = {"candidates": [1, 2, 3], "goal": 1, "target": 1}
    codes = np.zeros((2, 4), dtype=int)
    assert collision_report([a, b], codes)["unavoidable_errors"] == 1
    assert collision_report([a, b], codes)["ceiling"] == 0.5
    assert collision_report([a, {**b, "candidates": [3, 2, 1]}], codes)["unavoidable_errors"] == 0
    codes[1, 0] = 1
    assert collision_report([a, b], codes)["unavoidable_errors"] == 0


def test_edit_fit_recovers_factorised_rule_without_eval_codes():
    m = manifest()
    codes = np.array([list(r["category"]) + [0] for r in m["images"]])
    rules = fit_edits(m, codes, 42)
    mutated = codes.copy()
    for i, r in enumerate(m["images"]):
        if not r["id"].startswith("train_fit/"):
            mutated[i] = 3
    assert fit_edits(m, mutated, 42) == rules
    for name, r in rules.items():
        f, a, b = map(int, name.split(":"))
        expected = [-1] * 4
        expected[f] = b
        assert r["rule"] == expected and r["score"] == 1
        assert all(sum(c) % 2 == 0 for c in r["calibration_contexts"])
        assert all(np.array_equal(np.array(x) >= 0, np.array(expected) >= 0) for x in r["random"])
        src = np.array([[a, a, a, 0]])
        result = rewrite(src, r["rule"])
        assert result[0, f] == b


def test_feature_cache_agrees_with_full_consumer():
    torch.set_num_threads(1)
    torch.manual_seed(3)
    c = SelectionConsumer("learned", 4, 4).eval()
    bank = torch.randint(0, 256, (9, 3, 32, 32), dtype=torch.uint8)
    ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7, 8]])
    z = torch.tensor([[0, 1, 2, 3], [2, 2, 1, 0]])
    with torch.no_grad():
        direct = c(bank[ids], code_program(z))
        cached = cached_logits(c, c.vision(bank), ids, z)
    torch.testing.assert_close(direct, cached)
