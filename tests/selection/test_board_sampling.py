"""Balance, recovery and exact gradients for shared-board informative sampling."""

import copy
from itertools import combinations

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.object_selection.board_sampling import (
    BoardSampler,
    grouped_prediction,
    training_losses,
)
from experiments.object_selection.model import SelectionConsumer, SelectionProducer


def toy():
    images, splits, covers = [], {}, {}
    for split in ("train_fit", "train_outer_query"):
        goals, candidates = {}, {}
        for c in range(4):
            for role, dest in (("goal", goals), ("candidate", candidates)):
                dest[c] = []
                for view in range(2):
                    dest[c].append(len(images))
                    images.append({"category": [c, 0, 0], "id": f"{split}/{role}/{c}/{view}"})
        rows = []
        blocks = list(combinations(range(4), 2))
        board = 0
        for block in blocks:
            for variant in range(2):
                for target, c in enumerate(block):
                    for goal in goals[c]:
                        rows.append(
                            {
                                "board": board,
                                "candidates": [candidates[b][variant] for b in block],
                                "goal": goal,
                                "target": target,
                                "task": str(c),
                            }
                        )
                board += 1
        splits[split] = rows
        covers[split] = [[[c, 0, 0] for c in block] for block in blocks]
    return {
        "images": images,
        "splits": splits,
        "cover_blocks": covers,
        "candidate_count": 2,
        "cover_repeats": {s: 2 for s in splits},
        "views": [2, 2],
    }


def test_exact_target_balance_and_identical_class_schedule_despite_priorities():
    manifest = toy()
    hard = BoardSampler(manifest, 0, True)
    uniform = BoardSampler(manifest, 0, False)
    hard.refresh(np.arange(len(hard.rows), dtype=float) ** 2)
    for _ in range(10):
        _, a = hard.next(6)
        _, b = uniform.next(6)
        assert [hard.rows[i]["task"] for i in a] == [uniform.rows[i]["task"] for i in b]
    assert set(hard.target_counts.values()) == {30}
    state = hard.state_dict()
    other = BoardSampler(manifest, 0, True)
    other.load_state_dict(state)
    for _ in range(10):
        a, b = hard.next(3)
        c, d = other.next(3)
        assert np.array_equal(a, c) and np.array_equal(b, d)
    with pytest.raises(ValueError):
        hard.refresh([-1] * len(hard.rows))


def test_mixture_favours_hard_cases_without_removing_uniform_support():
    sampler = BoardSampler(toy(), 10, True)
    draws = [sampler.choose([0, 1], [0, 100]) for _ in range(10000)]
    assert 0.72 < np.mean(draws) < 0.78


def test_shared_features_match_full_forward_and_all_parameter_gradients():
    manifest = toy()
    sampler = BoardSampler(manifest, 0, False)
    bank = torch.randint(0, 256, (len(manifest["images"]), 3, 32, 32), dtype=torch.uint8)
    p, c = SelectionProducer(score_normalisation="slot_layernorm"), SelectionConsumer()
    pp, cc = copy.deepcopy(p), copy.deepcopy(c)
    boards, queries = sampler.next(3)
    scores, targets = grouped_prediction(p, c, bank, sampler, boards, queries)
    rows = [sampler.rows[i] for i in queries]
    reference = cc(
        bank[torch.tensor([r["candidates"] for r in rows])],
        pp(bank[torch.tensor([r["goal"] for r in rows])]),
    )
    torch.testing.assert_close(scores, reference, rtol=1e-5, atol=1e-6)
    F.cross_entropy(scores, targets).backward()
    F.cross_entropy(reference, targets).backward()
    for a, b in zip(
        list(p.parameters()) + list(c.parameters()), list(pp.parameters()) + list(cc.parameters())
    ):
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=1e-6)
    losses = training_losses(p, c, bank, sampler)
    allrows = sampler.rows
    with torch.no_grad():
        expected = F.cross_entropy(
            c(
                bank[torch.tensor([r["candidates"] for r in allrows])],
                p(bank[torch.tensor([r["goal"] for r in allrows])]),
            ),
            torch.tensor([r["target"] for r in allrows]),
            reduction="none",
        )
    np.testing.assert_allclose(losses, expected.numpy(), rtol=1e-5, atol=1e-6)
