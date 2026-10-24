"""Final record counts, not just greedy tie breaks, must balance target classes."""

import copy
from collections import Counter
from itertools import combinations

import pytest

from experiments.object_selection.balanced_cover import repeated_balanced_cover
from experiments.object_selection.data import SPLITS, validate_declaration
from experiments.object_selection.pair_cover import declare, required_pairs


@pytest.mark.parametrize("k", [2, 3, 7, 55, 56])
def test_repeated_greedy_cover_balances_id_and_retains_every_pair(k):
    pool = tuple(range(56))
    blocks, report = repeated_balanced_cover(pool, pool, k, 24, restarts=2)
    counts = Counter(v for b in blocks for v in b)
    assert len(counts) == 56 and len(set(counts.values())) == 1
    assert all(len(set(b)) == k for b in blocks)
    assert set().union(*(set(combinations(b, 2)) for b in blocks)) == set(combinations(pool, 2))
    keys = [t["selection_key"] for t in report["trials"]]
    assert report["trials"][report["selected_attempt"]]["selection_key"] == min(keys)


@pytest.mark.parametrize("k", [2, 7, 56])
def test_balances_only_held_out_targets_without_dropping_ood_distractors(k):
    pool, targets = tuple(range(64)), set(range(8))
    blocks, _ = repeated_balanced_cover(pool, targets, k, 24, restarts=2)
    counts = Counter(v for b in blocks for v in b if v in targets)
    assert len(set(counts.values())) == 1
    assert all(set(b) & targets and len(set(b)) == k for b in blocks)
    assert required_pairs(pool, targets) <= set().union(*(set(combinations(b, 2)) for b in blocks))


@pytest.fixture(scope="module")
def balanced_manifest():
    return declare(
        22,
        (2,) * 5,
        candidate_count=7,
        min_fit_labels=1800,
        balance_targets=True,
        greedy_restarts=2,
    )


def test_actual_record_targets_remain_equal_after_goal_views_and_repeats(balanced_manifest):
    m = balanced_manifest
    assert m["schema"] == "object-selection-pair-cover-balanced-v1"
    assert m["cover_repeats"]["train_fit"] > 1
    for split in SPLITS:
        counts = Counter(r["task"] for r in m["splits"][split])
        assert len(counts) == (8 if split == "test_ood" else 56)
        assert max(counts.values()) - min(counts.values()) == 0
        assert len(m["balance_search"][split]["trials"]) == 2
    validate_declaration(m)


def test_reject_imbalanced_records_even_when_metadata_is_repaired(balanced_manifest):
    m = copy.deepcopy(balanced_manifest)
    split = "train_fit"
    rows = m["splits"][split]
    board = rows[0]["board"]
    rows[:] = [r for r in rows if r["board"] != board]
    mapping = {b: i for i, b in enumerate(sorted({r["board"] for r in rows}))}
    for r in rows:
        r["board"] = mapping[r["board"]]
    m["board_count"][split] = len(mapping)
    m["cover_block_count"][split] = len(mapping)
    m["cover_repeats"][split] = 1
    m["records_per_category"][split] = dict(Counter(r["task"] for r in rows))
    with pytest.raises(ValueError, match="Final target frequencies differ by more than one"):
        validate_declaration(m)


def test_budget_includes_balance_and_search_is_reproducible(balanced_manifest):
    m = balanced_manifest
    repeat = declare(
        22,
        (2,) * 5,
        candidate_count=7,
        min_fit_labels=1800,
        balance_targets=True,
        greedy_restarts=2,
    )
    assert repeat == m
    budgets = [m["planned_records"][s] for s in SPLITS]
    budgets[2] = m["minimum_coverage_records"]["val_id"] - 1
    with pytest.raises(ValueError, match="val_id: sample budget.*below"):
        declare(
            22,
            (2,) * 5,
            candidate_count=7,
            min_fit_labels=1800,
            balance_targets=True,
            greedy_restarts=2,
            sample_budgets=budgets,
        )
    with pytest.raises(ValueError, match="greedy_restarts"):
        declare(
            22,
            (2,) * 5,
            candidate_count=7,
            min_fit_labels=0,
            balance_targets=True,
            greedy_restarts=0,
        )
