"""Pair coverage must force distinct class codes at every supported candidate count."""

import copy
from collections import Counter, defaultdict
from itertools import combinations

import pytest

from experiments.object_selection.data import SPLITS, validate_declaration
from experiments.object_selection.pair_cover import declare, greedy_cover, required_pairs


@pytest.mark.parametrize("k", [2, 3, 7, 56])
def test_greedy_cover_is_complete_and_deterministic(k):
    pool = tuple(range(56))
    blocks = greedy_cover(pool, pool, k, 24)
    assert blocks == greedy_cover(reversed(pool), pool, k, 24)
    assert len(set(blocks)) == len(blocks)
    assert all(len(set(b)) == k for b in blocks)
    assert set().union(*(set(combinations(b, 2)) for b in blocks)) == set(combinations(pool, 2))


@pytest.mark.parametrize("k", [0, 1, -1, 57, True, 2.5])
def test_invalid_candidate_count_rejected(k):
    with pytest.raises(ValueError, match="candidate_count"):
        declare(candidate_count=k, min_fit_labels=0)


@pytest.fixture(scope="module")
def declaration():
    return declare(22, (2,) * 5, candidate_count=7, min_fit_labels=0)


def test_all_views_of_every_class_pair_have_identical_contexts(declaration):
    m = declaration
    assert list(m["splits"])[:2] == ["test_id", "test_ood"]
    for split, rows in m["splits"].items():
        grouped = defaultdict(list)
        for r in rows:
            assert len(r["candidates"]) == 7
            grouped[r["board"]].append(r)
        witnessed = set()
        for group in grouped.values():
            assert len({tuple(r["candidates"]) for r in group}) == 1
            goals = defaultdict(set)
            for r in group:
                goals[tuple(r["factors"])].add(r["goal"])
            assert all(len(ids) == 2 for ids in goals.values())
            for a, b in combinations(sorted(goals), 2):
                # All four cross-view combinations are presented on the same board.
                assert len({(x, y) for x in goals[a] for y in goals[b]}) == 4
                witnessed.add((a, b))
        targets = sorted({tuple(r["factors"]) for r in rows})
        assert witnessed == set(combinations(targets, 2))
        assert len(witnessed) == (28 if split == "test_ood" else 1540)
        # No code is unique in meaning: merging ANY pair of classes makes at
        # least one fixed-board code demand different target indices.
        for a, b in witnessed:
            assert any({a, b} <= {tuple(r["factors"]) for r in g} for g in grouped.values())


@pytest.mark.parametrize(
    "corruption", ["missing_view", "changed_candidates", "wrong_role", "missing_pair", "budget"]
)
def test_deliberate_breaks_rejected(declaration, corruption):
    m = copy.deepcopy(declaration)
    split = "train_fit"
    rows = m["splits"][split]
    if corruption == "missing_view":
        rows.pop()
        m["records_per_category"][split] = dict(Counter(r["task"] for r in rows))
    elif corruption == "changed_candidates":
        r = rows[0]
        a, b = [j for j in range(7) if j != r["target"]][:2]
        r["candidates"][a], r["candidates"][b] = r["candidates"][b], r["candidates"][a]
    elif corruption == "wrong_role":
        r = rows[0]
        j = next(j for j in range(7) if j != r["target"])
        category = m["images"][r["candidates"][j]]["category"]
        r["candidates"][j] = next(
            i
            for i, im in enumerate(m["images"])
            if im["id"].startswith(split + "/goal/") and im["category"] == category
        )
    elif corruption == "budget":
        m["sample_budgets"][split] = len(rows) - 1
    else:
        # Remove EVERY board witnessing one edge, and repair all declared counts.
        # Only an independent check of actual pair coverage catches this.
        first = rows[0]
        pair = {tuple(m["images"][i]["category"]) for i in first["candidates"][:2]}
        removed = {
            r["board"]
            for r in rows
            if pair <= {tuple(m["images"][i]["category"]) for i in r["candidates"]}
        }
        rows[:] = [r for r in rows if r["board"] not in removed]
        mapping = {b: i for i, b in enumerate(sorted({r["board"] for r in rows}))}
        for r in rows:
            r["board"] = mapping[r["board"]]
        m["board_count"][split] = m["cover_block_count"][split] = len(mapping)
        m["planned_records"][split] = m["minimum_coverage_records"][split] = len(rows)
        m["records_per_category"][split] = dict(Counter(r["task"] for r in rows))
    with pytest.raises(
        ValueError, match="Missing required category pair" if corruption == "missing_pair" else None
    ):
        validate_declaration(m)


def test_sample_budget_floor_and_exact_boundary(declaration):
    minimum = [declaration["minimum_coverage_records"][s] for s in SPLITS]
    accepted = declare(22, (2,) * 5, candidate_count=7, min_fit_labels=0, sample_budgets=minimum)
    assert all(len(accepted["splits"][s]) == n for s, n in zip(SPLITS, minimum))
    minimum[0] -= 1
    with pytest.raises(ValueError, match="below.*complete greedy cover"):
        declare(22, (2,) * 5, candidate_count=7, min_fit_labels=0, sample_budgets=minimum)


def test_fit_label_budget_and_view_capacity():
    # Pair-only comparisons: 1540 boards * 2 labels; two covers provide 6160.
    m = declare(22, (2, 1, 1, 1, 1), candidate_count=2, min_fit_labels=4000)
    assert m["cover_repeats"]["train_fit"] == 2
    assert len(m["splits"]["train_fit"]) == 6160 * 2
    with pytest.raises(ValueError, match="Insufficient unique candidate views"):
        declare(22, (1,) * 5, candidate_count=56, min_fit_labels=57)
    budgets = [m["planned_records"][s] for s in SPLITS]
    budgets[0] -= 1
    with pytest.raises(ValueError, match="below.*min_fit_labels"):
        declare(22, (2, 1, 1, 1, 1), candidate_count=2, min_fit_labels=4000, sample_budgets=budgets)


def test_ood_covers_targets_against_every_distractor(declaration):
    rows = declaration["splits"]["test_ood"]
    targets = {tuple(r["factors"]) for r in rows}
    pool, witnessed = set(), set()
    for r in rows:
        actual = sorted(tuple(declaration["images"][i]["category"]) for i in r["candidates"])
        pool.update(actual)
        witnessed.update(combinations(actual, 2))
    assert len(targets) == 8 and len(pool) == 64
    assert len(required_pairs(pool, targets)) == 476
    assert required_pairs(pool, targets) <= witnessed


@pytest.mark.parametrize("k", [2, 7])
def test_training_and_collision_diagnostics_use_actual_candidate_count(tmp_path, k):
    import json

    import torch

    from experiments.object_selection.continue_training import train_more
    from experiments.object_selection.data import SelectionRecords
    from experiments.object_selection.estimator_comparison import GradientProbe
    from experiments.object_selection.model import SelectionConsumer, SelectionProducer

    m = declare(22, (1,) * 5, candidate_count=k, min_fit_labels=0)
    bank = torch.randint(0, 256, (len(m["images"]), 3, 32, 32), dtype=torch.uint8)
    pool = SelectionRecords(bank, m["splits"]["train_fit"][:8], "train_fit")
    p, c = SelectionProducer(score_normalisation="slot_layernorm"), SelectionConsumer()
    cfg = {
        "batch_size": 2,
        "learning_rate": 0.001,
        "lr_schedule": {"name": "warmup_cosine", "warmup_updates": 1, "final_ratio": 0.1},
    }
    settings = {
        "additional_updates": 2,
        "seed": 0,
        "save_interval": 1,
        "diagnostic_interval": 1,
        "optimiser_initialisation": "fresh Adam",
    }
    costs = train_more(
        p,
        c,
        pool,
        cfg,
        settings,
        "cpu",
        tmp_path,
        {},
        {"updates": 0},
        diagnostic_callback=GradientProbe(pool.batch([0, 1])),
    )
    assert costs["updates"] == 2
    trace = json.loads((tmp_path / "training-code-usage.json").read_text())
    assert len(trace) == 3
    assert all(r["gradient_diagnostic"]["all_gradients_finite"] for r in trace)
    p.eval()
    batch = pool.batch(range(8))
    with torch.no_grad():
        goal = p(batch["goal"]).ids
        candidates = p(batch["candidates"].flatten(0, 1)).ids.reshape(8, k, -1)
    matches = (candidates == goal[:, None]).all(-1)
    expected_target = float(matches.gather(1, batch["target"][:, None]).float().mean())
    matches.scatter_(1, batch["target"][:, None], False)
    assert trace[-1]["target_render_code_agreement"] == expected_target
    assert trace[-1]["any_distractor_code_collision"] == float(matches.any(-1).float().mean())
    saved = torch.load(tmp_path / "recovery.pt", weights_only=False)
    assert all(int(s["step"]) == 2 for s in saved["optimiser"]["state"].values())
