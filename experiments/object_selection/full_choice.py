"""Separate full-choice corpus: shared candidate boards rule out class-code aliases."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from language_regularisation.common.provenance import seed_for, write_json
from language_regularisation.data.manipulation.categories import categories

from .data import SPLITS, digest, validate_declaration
from .data import declare as declare_original

SCHEMA = "object-selection-full-choice-v1"
DEFAULT_BOARDS = (160, 5, 3, 3, 18)


def declare(seed=231026, views=(24, 8, 8, 8, 8), boards=DEFAULT_BOARDS):
    """Each fixed board is paired with every view of every allowed target class."""
    if len(boards) != 5 or any(type(n) is not int or n < 1 for n in boards):
        raise ValueError("Five positive integer board budgets required")
    # Preserve original render identities, roles, partitioning and final-first order.
    manifest = declare_original(seed, views, (1,) * 5)
    manifest.update(
        schema=SCHEMA,
        boards_per_split=list(boards),
        episodes_per_category=[v * b for v, b in zip(views, boards)],
        candidate_count={s: 64 if s == "test_ood" else 56 for s in SPLITS},
        distractor_policy="all other categories in the split candidate pool",
    )
    images = manifest["images"]
    for index in (3, 4, 0, 1, 2):
        split = SPLITS[index]
        candidates = defaultdict(list)
        goals = []
        allowed_targets = {c.tuple for c in categories("ood" if split == "test_ood" else "train")}
        for i, image in enumerate(images):
            if image["id"].startswith(split + "/candidate/"):
                candidates[tuple(image["category"])].append(i)
            if (
                image["id"].startswith(split + "/goal/")
                and tuple(image["category"]) in allowed_targets
            ):
                goals.append(i)
        rows = []
        for board in range(boards[index]):
            rng = np.random.default_rng(seed_for("selection-full-choice-board", seed, split, board))
            candidate_ids = [int(rng.choice(ids)) for _, ids in sorted(candidates.items())]
            rng.shuffle(candidate_ids)
            target_position = {tuple(images[i]["category"]): j for j, i in enumerate(candidate_ids)}
            for goal in goals:
                category = tuple(images[goal]["category"])
                rows.append(
                    {
                        "id": f"{split}/full-choice/{board}/{images[goal]['id'].split('/goal/')[1]}",
                        "task": images[goal]["id"].split("/")[2],
                        "goal": goal,
                        "candidates": candidate_ids.copy(),
                        "target": target_position[category],
                        "factors": category,
                        "board": board,
                    }
                )
        rng = np.random.default_rng(seed_for("selection-full-choice-order", seed, split))
        manifest["splits"][split] = [rows[i] for i in rng.permutation(len(rows))]
    validate_declaration(manifest)
    return manifest


def validate_full_choice(manifest):
    """Reject lost counterfactuals, partial boards, role leakage and omitted views."""
    images = manifest["images"]
    if len(manifest["boards_per_split"]) != 5:
        raise ValueError("Invalid board budgets")
    for index, split in enumerate(SPLITS):
        pool = {c.tuple for c in categories("all" if split == "test_ood" else "train")}
        targets = {c.tuple for c in categories("ood" if split == "test_ood" else "train")}
        goals = {
            i
            for i, image in enumerate(images)
            if image["id"].startswith(split + "/goal/") and tuple(image["category"]) in targets
        }
        if len(goals) != len(targets) * manifest["views"][index]:
            raise ValueError("Incomplete goal view allocation")
        if manifest["candidate_count"][split] != len(pool):
            raise ValueError("Full-choice candidate count mismatch")
        grouped = defaultdict(list)
        for row in manifest["splits"][split]:
            grouped[row["board"]].append(row)
        budget = manifest["boards_per_split"][index]
        if type(budget) is not int or budget < 1 or set(grouped) != set(range(budget)):
            raise ValueError("Incomplete board allocation")
        if manifest["episodes_per_category"][index] != budget * manifest["views"][index]:
            raise ValueError("Full-choice episode budget mismatch")
        for rows in grouped.values():
            reference = rows[0]["candidates"]
            if {tuple(images[i]["category"]) for i in reference} != pool:
                raise ValueError("Incomplete candidate pool")
            if any(not images[i]["id"].startswith(split + "/candidate/") for i in reference):
                raise ValueError("Candidate role mismatch")
            if len(rows) != len(goals) or {r["goal"] for r in rows} != goals:
                raise ValueError("Incomplete shared-board goal coverage")
            if any(r["candidates"] != reference for r in rows):
                raise ValueError("Shared candidate board changed between goals")


def generate(output, source, *, boards=DEFAULT_BOARDS):
    """Materialise the historical full-choice declaration from verified images."""
    return materialise_from_bank(
        output, source, lambda original: declare(original["seed"], tuple(original["views"]), boards)
    )


def materialise_from_bank(output, source, declaration_factory):
    """Shared immutable bank copier; retain rendering and declaration provenance."""
    from .run import sources

    output, source = Path(output), Path(source)
    complete = json.loads((source / "complete.json").read_text())
    for filename, key in (("manifest.json", "manifest_sha256"), ("images.npy", "images_sha256")):
        if digest(source / filename) != complete[key]:
            raise ValueError("Source dataset checksum mismatch")
    original = json.loads((source / "manifest.json").read_text())
    validate_declaration(original)
    manifest = declaration_factory(original)
    validate_declaration(manifest)
    if json.dumps(manifest["images"], sort_keys=True) != json.dumps(
        original["images"], sort_keys=True
    ):
        raise ValueError("Source render identities differ")
    bank = np.load(source / "images.npy", mmap_mode="r")
    if bank.dtype != np.uint8 or bank.shape != (len(manifest["images"]), 128, 128, 3):
        raise ValueError("Source image array has wrong shape or dtype")
    manifest["source_hashes"] = sources()
    manifest["render_bank_origin"] = {
        "path": str(source.resolve()),
        "complete_sha256": digest(source / "complete.json"),
        "manifest_sha256": complete["manifest_sha256"],
        "images_sha256": complete["images_sha256"],
        "source_hashes": original["source_hashes"],
        "operation": "byte-for-byte copy; no new rendering or model inference",
    }
    output.mkdir(parents=True, exist_ok=False)
    try:
        write_json(output / "manifest.json", manifest)
        shutil.copyfile(source / "images.npy", output / "images.npy")
        if digest(output / "images.npy") != complete["images_sha256"]:
            raise ValueError("Copied image checksum mismatch")
        root = Path(__file__).resolve().parents[2]
        for relative, expected in manifest["source_hashes"].items():
            destination = output / "sources" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, destination)
            if digest(destination) != expected:
                raise ValueError("Source changed while materialising dataset")
        write_json(
            output / "complete.json",
            {
                "manifest_sha256": digest(output / "manifest.json"),
                "images_sha256": complete["images_sha256"],
                "images": len(bank),
                "records": {s: len(rows) for s, rows in manifest["splits"].items()},
                "schema": manifest["schema"],
            },
        )
    except BaseException as exc:
        write_json(output / "interrupted.json", {"error": repr(exc), "retained": True})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    generate(args.output, args.source_dataset)


if __name__ == "__main__":
    main()
