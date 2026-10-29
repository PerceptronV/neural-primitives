"""Greedy pair-cover datasets with a configurable number of candidate objects."""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from language_regularisation.common.provenance import seed_for

from .data import SPLITS, validate_declaration
from .data import declare as declare_original
from .full_choice import materialise_from_bank
from .ontology import GRID3_SCHEMA, grid3_image_manifest, selection_categories

SCHEMA = "object-selection-pair-cover-v1"


def required_pairs(pool, targets):
    """Include every pair involving an allowed target; OOD ID-only pairs are irrelevant."""
    targets = set(targets)
    return {pair for pair in combinations(sorted(pool), 2) if set(pair) & targets}


def greedy_cover(pool, targets, candidate_count, seed):
    """Cover all required edges with k-cliques; never assume the cover is minimal."""
    pool, targets = tuple(sorted(pool)), set(targets)
    if type(candidate_count) is not int or not 2 <= candidate_count <= len(pool):
        raise ValueError("candidate_count must be an integer between 2 and the pool size")
    if not targets or not targets <= set(pool):
        raise ValueError("Targets must be a nonempty subset of the candidate pool")
    rng = random.Random(seed)
    pairs = sorted(required_pairs(pool, targets))
    rng.shuffle(pairs)
    priority = {p: i for i, p in enumerate(pairs)}
    vertices = list(pool)
    rng.shuffle(vertices)
    rank = {v: i for i, v in enumerate(vertices)}
    uncovered, usage, blocks = set(pairs), Counter(), []
    while uncovered:
        anchor = min(uncovered, key=lambda p: (sum(usage[v] for v in p), priority[p]))
        block = list(anchor)
        while len(block) < candidate_count:

            def score(v, current=tuple(block)):
                gain = sum(tuple(sorted((v, u))) in uncovered for u in current)
                return gain, -usage[v], -rank[v]

            block.append(max((v for v in pool if v not in block), key=score))
        block = tuple(sorted(block))
        uncovered.difference_update(combinations(block, 2))
        usage.update(block)
        blocks.append(block)
    return blocks


def declare(
    seed=231026,
    views=(24, 8, 8, 8, 8),
    *,
    candidate_count=7,
    min_fit_labels=8192,
    sample_budgets=None,
    balance_targets=False,
    greedy_restarts=16,
    ontology=None,
):
    """Pair each fixed candidate board with every goal view of each allowed target on it."""
    category_count = len(selection_categories("train", ontology))
    if type(candidate_count) is not int or not 2 <= candidate_count <= category_count:
        raise ValueError(
            f"candidate_count must be an integer from 2 to {category_count} for this corpus"
        )
    if ontology is not None and not balance_targets:
        raise ValueError("Grid3 requires balanced target coverage")
    if type(min_fit_labels) is not int or min_fit_labels < 0:
        raise ValueError("min_fit_labels must be a nonnegative integer")
    if sample_budgets is not None and (
        len(sample_budgets) != 5 or any(type(n) is not int or n < 0 for n in sample_budgets)
    ):
        raise ValueError("Five nonnegative integer sample budgets required")
    manifest = (
        declare_original(seed, views, (1,) * 5)
        if ontology is None
        else grid3_image_manifest(seed, views)
    )
    manifest.pop("episodes_per_category", None)
    manifest.update(
        schema=SCHEMA,
        candidate_count=candidate_count,
        min_fit_labels=min_fit_labels,
        algorithm="greedy uncovered pairs; maximum new edges; least-used class; seeded ties",
        sample_budgets={},
        minimum_coverage_records={},
        planned_records={},
        board_count={},
        cover_block_count={},
        cover_repeats={},
        records_per_category={},
    )
    if balance_targets:
        manifest.update(
            schema="object-selection-pair-cover-balanced-v1" if ontology is None else GRID3_SCHEMA,
            algorithm="repeated greedy cover; exact target balancing; least concentrated pair counts",
            max_target_count_difference=1,
            greedy_restarts=greedy_restarts,
            cover_blocks={},
            balance_search={},
        )
    images = manifest["images"]
    for index in (3, 4, 0, 1, 2):
        split = SPLITS[index]
        pool = tuple(
            c.tuple
            for c in selection_categories("all" if split == "test_ood" else "train", ontology)
        )
        targets = {
            c.tuple
            for c in selection_categories("ood" if split == "test_ood" else "train", ontology)
        }
        if balance_targets:
            from .balanced_cover import repeated_balanced_cover

            blocks, search = repeated_balanced_cover(
                pool, targets, candidate_count, seed_for("pair-cover", seed, split), greedy_restarts
            )
            manifest["cover_blocks"][split] = blocks
            manifest["balance_search"][split] = search
        else:
            blocks = greedy_cover(
                pool, targets, candidate_count, seed_for("pair-cover", seed, split)
            )
        labels_per_cover = sum(len(set(block) & targets) for block in blocks)
        repeats = (
            max(1, math.ceil(min_fit_labels / labels_per_cover)) if split == "train_fit" else 1
        )
        minimum = labels_per_cover * views[index]
        planned = minimum * repeats
        budget = planned if sample_budgets is None else sample_budgets[index]
        if budget < minimum:
            raise ValueError(
                f"{split}: sample budget {budget} is below the {minimum} records required for this complete greedy cover (including all goal views)"
            )
        if budget < planned:
            raise ValueError(
                f"{split}: sample budget {budget} covers all pairs but is below the {planned} records required by min_fit_labels={min_fit_labels}"
            )
        manifest["sample_budgets"][split] = budget
        manifest["minimum_coverage_records"][split] = minimum
        manifest["planned_records"][split] = planned
        context_space = views[index] ** candidate_count
        if max(Counter(blocks).values()) * repeats > context_space:
            raise ValueError(
                "Insufficient unique candidate views for the requested fit label budget"
            )
        candidates, goals = defaultdict(list), defaultdict(list)
        for i, image in enumerate(images):
            if image["id"].startswith(split + "/candidate/"):
                candidates[tuple(image["category"])].append(i)
            if image["id"].startswith(split + "/goal/"):
                goals[tuple(image["category"])].append(i)
        rows, board = [], 0
        occurrences = Counter()
        for block_index, block in enumerate(blocks):
            # A seeded permutation of all joint candidate-view assignments prevents
            # duplicate canonical labels, even for k=2 or near-exhausted view pools.
            rng = random.Random(
                seed_for("pair-cover-balanced-views", seed, split, block)
                if balance_targets
                else seed_for("pair-cover-views", seed, split, block_index)
            )
            repeat_offset = occurrences[block] * repeats if balance_targets else 0
            occurrences[block] += 1
            offset = rng.randrange(context_space)
            stride = rng.randrange(1, context_space + 1)
            while math.gcd(stride, context_space) != 1:
                stride = rng.randrange(1, context_space + 1)
            for repeat in range(repeats):
                assignment = (offset + (repeat_offset + repeat) * stride) % context_space
                candidate_ids = []
                for category in block:
                    candidate_ids.append(candidates[category][assignment % views[index]])
                    assignment //= views[index]
                order = random.Random(seed_for("pair-cover-order", seed, split, board))
                order.shuffle(candidate_ids)
                for position, candidate in enumerate(candidate_ids):
                    category = tuple(images[candidate]["category"])
                    if category not in targets:
                        continue
                    for goal in goals[category]:
                        rows.append(
                            {
                                "id": f"{split}/pair-cover/{board}/{images[goal]['id'].split('/goal/')[1]}",
                                "task": images[goal]["id"].split("/")[2],
                                "goal": goal,
                                "candidates": candidate_ids.copy(),
                                "target": position,
                                "factors": category,
                                "board": board,
                            }
                        )
                board += 1
        rng = np.random.default_rng(seed_for("pair-cover-record-order", seed, split))
        manifest["splits"][split] = [rows[i] for i in rng.permutation(len(rows))]
        manifest["board_count"][split] = board
        manifest["cover_block_count"][split] = len(blocks)
        manifest["cover_repeats"][split] = repeats
        manifest["records_per_category"][split] = dict(
            sorted(Counter(r["task"] for r in rows).items())
        )
    validate_declaration(manifest)
    return manifest


def validate_pair_cover(manifest):
    """Audit actual records, not a declared promise of pair coverage."""
    k = manifest["candidate_count"]
    ontology = manifest.get("ontology")
    if type(k) is not int or not 2 <= k <= len(selection_categories("train", ontology)):
        raise ValueError("Invalid pair-cover candidate count")
    if type(manifest["min_fit_labels"]) is not int or manifest["min_fit_labels"] < 0:
        raise ValueError("Invalid fit label budget")
    balanced = manifest["schema"] in {"object-selection-pair-cover-balanced-v1", GRID3_SCHEMA}
    if balanced and manifest["max_target_count_difference"] != 1:
        raise ValueError("Target balance bound must be at most one")
    images = manifest["images"]
    for index, split in enumerate(SPLITS):
        pool = {
            c.tuple
            for c in selection_categories("all" if split == "test_ood" else "train", ontology)
        }
        targets = {
            c.tuple
            for c in selection_categories("ood" if split == "test_ood" else "train", ontology)
        }
        goals = defaultdict(set)
        for i, image in enumerate(images):
            if image["id"].startswith(split + "/goal/"):
                goals[tuple(image["category"])].add(i)
        if any(len(goals[t]) != manifest["views"][index] for t in targets):
            raise ValueError("Incomplete goal view allocation")
        grouped = defaultdict(list)
        rows = manifest["splits"][split]
        for row in rows:
            grouped[row["board"]].append(row)
        if set(grouped) != set(range(manifest["board_count"][split])):
            raise ValueError("Incomplete board allocation")
        if (
            manifest["board_count"][split]
            != manifest["cover_block_count"][split] * manifest["cover_repeats"][split]
        ):
            raise ValueError("Cover budget mismatch")
        if dict(Counter(r["task"] for r in rows)) != manifest["records_per_category"][split]:
            raise ValueError("Category record counts disagree")
        counts = Counter(r["task"] for r in rows)
        if balanced and max(counts.values()) - min(counts.values()) > 1:
            raise ValueError("Final target frequencies differ by more than one")
        class_blocks, covered, canonical = set(), set(), set()
        block_counts = Counter()
        for group in grouped.values():
            reference = group[0]["candidates"]
            actual = {tuple(images[i]["category"]) for i in reference}
            if len(reference) != k or len(actual) != k or not actual <= pool:
                raise ValueError("Invalid candidate classes")
            if any(not images[i]["id"].startswith(split + "/candidate/") for i in reference):
                raise ValueError("Candidate role mismatch")
            if any(r["candidates"] != reference for r in group):
                raise ValueError("Shared candidate board changed between goals")
            expected_goals = set().union(*(goals[t] for t in actual & targets))
            if (
                not expected_goals
                or len(group) != len(expected_goals)
                or {r["goal"] for r in group} != expected_goals
            ):
                raise ValueError("Incomplete shared-board goal coverage")
            for r in group:
                if r["task"] != images[r["goal"]]["id"].split("/")[2]:
                    raise ValueError("Goal task identity mismatch")
            class_blocks.add(tuple(sorted(actual)))
            block_counts[tuple(sorted(actual))] += 1
            covered.update(combinations(sorted(actual), 2))
            for i in reference:
                if tuple(images[i]["category"]) in targets:
                    key = (tuple(sorted(reference)), i)
                    if key in canonical:
                        raise ValueError("Repeated canonical labelled board")
                    canonical.add(key)
        if balanced:
            declared = [tuple(tuple(c) for c in b) for b in manifest["cover_blocks"][split]]
            expected_counts = Counter(declared)
            expected_counts = Counter(
                {b: n * manifest["cover_repeats"][split] for b, n in expected_counts.items()}
            )
            if (
                block_counts != expected_counts
                or len(declared) != manifest["cover_block_count"][split]
            ):
                raise ValueError("Balanced block allocation disagrees with actual records")
            minimum = sum(len(set(b) & targets) for b in declared) * manifest["views"][index]
        else:
            minimum = sum(len(set(b) & targets) for b in class_blocks) * manifest["views"][index]
            if len(class_blocks) != manifest["cover_block_count"][split]:
                raise ValueError("Coverage minimum disagrees with actual class blocks")
        if minimum != manifest["minimum_coverage_records"][split]:
            raise ValueError("Coverage minimum disagrees with actual class blocks")
        budget = manifest["sample_budgets"][split]
        if type(budget) is not int or not minimum <= len(rows) <= budget:
            raise ValueError("Sample budget cannot accommodate complete coverage")
        if (
            len(rows) != manifest["planned_records"][split]
            or len(rows) != minimum * manifest["cover_repeats"][split]
        ):
            raise ValueError("Planned sample count disagrees with actual records")
        if not required_pairs(pool, targets) <= covered:
            raise ValueError("Missing required category pair")
        if split == "train_fit" and len(canonical) < manifest["min_fit_labels"]:
            raise ValueError("Insufficient distinct fit labels")


def generate(
    output,
    source,
    *,
    candidate_count=7,
    min_fit_labels=8192,
    sample_budgets=None,
    balance_targets=False,
    greedy_restarts=16,
):
    return materialise_from_bank(
        output,
        source,
        lambda original: declare(
            original["seed"],
            tuple(original["views"]),
            candidate_count=candidate_count,
            min_fit_labels=min_fit_labels,
            sample_budgets=sample_budgets,
            balance_targets=balance_targets,
            greedy_restarts=greedy_restarts,
            ontology=original.get("ontology"),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--candidate-count",
        type=int,
        default=7,
        help="Total objects per example, including the target (2 to 56).",
    )
    parser.add_argument(
        "--min-fit-labels",
        type=int,
        default=8192,
        help="Minimum distinct labelled candidate sets; goal views do not add labels.",
    )
    parser.add_argument(
        "--sample-budgets",
        type=int,
        nargs=5,
        help="Optional upper limits on records in train-fit/outer/val-ID/test-ID/test-OOD order; reject insufficient budgets, do not pad complete covers.",
    )
    parser.add_argument(
        "--balance-targets",
        action="store_true",
        help="Require final target frequencies to differ by at most one; emit a new balanced schema.",
    )
    parser.add_argument(
        "--greedy-restarts",
        type=int,
        default=16,
        help="Number of seeded greedy covers compared when balancing targets.",
    )
    args = parser.parse_args()
    generate(
        args.output,
        args.source_dataset,
        candidate_count=args.candidate_count,
        min_fit_labels=args.min_fit_labels,
        sample_budgets=args.sample_budgets,
        balance_targets=args.balance_targets,
        greedy_restarts=args.greedy_restarts,
    )


if __name__ == "__main__":
    main()
