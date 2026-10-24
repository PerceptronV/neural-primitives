"""The corpus must make class-code aliases incompatible with perfect selection."""

import copy
from collections import defaultdict

import pytest
import torch

from experiments.object_selection.data import SelectionRecords, validate_declaration
from experiments.object_selection.full_choice import declare
from experiments.object_selection.model import (
    SelectionAdapter,
    SelectionConsumer,
    SelectionProducer,
)


def test_every_goal_view_competes_on_identical_boards():
    m = declare(22, (2,) * 5, (2,) * 5)
    assert list(m["splits"])[:2] == ["test_id", "test_ood"]
    for split, rows in m["splits"].items():
        n = 8 if split == "test_ood" else 56
        assert len(rows) == n * 2 * 2
        boards = defaultdict(list)
        for row in rows:
            boards[row["board"]].append(row)
        for group in boards.values():
            assert len({tuple(r["candidates"]) for r in group}) == 1
            assert len({r["goal"] for r in group}) == n * 2
            assert len({r["target"] for r in group}) == n
            # A shared message has one answer on this identical board; the old
            # four-code colouring can score no more than four classes per view.
            by_code = defaultdict(list)
            for r in group:
                by_code[sum(r["factors"]) % 4].append(r["target"])
            maximum_correct = sum(max(v.count(t) for t in set(v)) for v in by_code.values())
            assert maximum_correct == 4 * 2


@pytest.mark.parametrize(
    "corruption", ["missing_goal", "changed_board", "missing_board", "wrong_role"]
)
def test_reject_broken_counterfactual_coverage(corruption):
    m = declare(22, (2,) * 5, (2,) * 5)
    rows = m["splits"]["train_fit"]
    if corruption == "missing_goal":
        rows.pop()
    elif corruption == "missing_board":
        m["splits"]["train_fit"] = [r for r in rows if r["board"] == 0]
    elif corruption == "changed_board":
        r = rows[0]
        a, b = [j for j in range(56) if j != r["target"]][:2]
        r["candidates"][a], r["candidates"][b] = r["candidates"][b], r["candidates"][a]
    else:
        r = rows[0]
        j = next(j for j in range(56) if j != r["target"])
        category = m["images"][r["candidates"][j]]["category"]
        r["candidates"][j] = next(
            i
            for i, im in enumerate(m["images"])
            if im["id"].startswith("train_fit/goal/") and im["category"] == category
        )
    with pytest.raises(ValueError):
        validate_declaration(m)


def test_existing_model_supports_full_choice_and_shared_code_cannot_change_answer():
    m = declare(22, (1,) * 5, (1,) * 5)
    rows = m["splits"]["train_fit"][:2]
    bank = torch.randint(0, 256, (len(m["images"]), 3, 32, 32), dtype=torch.uint8)
    batch = SelectionRecords(bank, rows, "train_fit").batch(range(2))
    p, c, a = (
        SelectionProducer(score_normalisation="slot_layernorm"),
        SelectionConsumer(),
        SelectionAdapter(),
    )
    z = a.produce(p, batch)
    logits = a.predict(c, batch, z)
    assert logits.shape == (2, 56)
    torch.nn.functional.cross_entropy(logits, batch["target"]).backward()
    assert any(t.grad is not None and t.grad.abs().sum() > 0 for t in p.parameters())
    same_goal = copy.copy(batch)
    same_goal["goal"] = batch["goal"][:1].expand_as(batch["goal"])
    with torch.no_grad():
        prediction = a.predict(c, same_goal, a.produce(p, same_goal))
    assert torch.equal(prediction[0], prediction[1])
    assert batch["target"][0] != batch["target"][1]
