"""Final-first, partition-disjoint real-rendered object-selection corpus."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from language_regularisation.common.provenance import seed_for, write_json
from language_regularisation.data.manipulation.categories import Category, categories
from language_regularisation.training.core import IndexedRecords

from .ontology import GRID3_SCHEMA, selection_categories, validate_grid3_images

SPLITS = ("train_fit", "train_outer_query", "val_id", "test_id", "test_ood")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def declare(seed=231026, views=(24, 8, 8, 8, 8), episodes=(200, 40, 20, 20, 140)):
    """Hard negatives differ in exactly one factor; targets and positions are balanced."""
    if len(views) != 5 or len(episodes) != 5 or min(*views, *episodes) < 1:
        raise ValueError("Five positive split budgets required")
    rows, images = {}, []
    # Declare final partitions first; image identities are never shared across splits or roles.
    for index in (3, 4, 0, 1, 2):
        split = SPLITS[index]
        pool = categories("all" if split == "test_ood" else "train")
        targets = categories("ood" if split == "test_ood" else "train")
        lookup = {}
        for role in ("goal", "candidate"):
            for category in pool:
                for view in range(views[index]):
                    key = (category.tuple, role, view)
                    lookup[key] = len(images)
                    identity = f"{split}/{role}/{category.identifier}/{view}"
                    images.append(
                        {
                            "id": identity,
                            "category": category.tuple,
                            "seed": seed_for("selection-render", seed, identity),
                        }
                    )
        records = []
        for category in targets:
            for trial in range(episodes[index]):
                identity = f"{split}/{category.identifier}/{trial}"
                rng = np.random.default_rng(seed_for("selection-episode", seed, identity))
                candidates = [category]
                for factor in range(3):
                    alternatives = [
                        c
                        for c in pool
                        if sum(a != b for a, b in zip(category.tuple, c.tuple)) == 1
                        and c.tuple[factor] != category.tuple[factor]
                    ]
                    candidates.append(alternatives[int(rng.integers(len(alternatives)))])
                # Balanced target positions, independently shuffled distractors.
                target = trial % 4
                negatives = [candidates[j] for j in rng.permutation([1, 2, 3])]
                negatives.insert(target, category)
                goal_view = int(rng.integers(views[index]))
                candidate_ids = [
                    lookup[(c.tuple, "candidate", int(rng.integers(views[index])))]
                    for c in negatives
                ]
                records.append(
                    {
                        "id": identity,
                        "task": category.identifier,
                        "goal": lookup[(category.tuple, "goal", goal_view)],
                        "candidates": candidate_ids,
                        "target": target,
                        "factors": category.tuple,
                    }
                )
        rng = np.random.default_rng(seed_for("selection-order", seed, split))
        rows[split] = [records[i] for i in rng.permutation(len(records))]
    declaration = {
        "schema": "object-selection-v1",
        "seed": seed,
        "views": list(views),
        "episodes_per_category": list(episodes),
        "images": images,
        "splits": rows,
        "renderer": "MuJoCo 3.3.7 render_exemplar, fixed camera, RGB 128x128",
        "candidate_count": 4,
        "target_semantics": "exact colour-size-shape match",
    }
    validate_declaration(declaration)
    return declaration


def validate_declaration(manifest):
    images = manifest["images"]
    full_choice = manifest["schema"] == "object-selection-full-choice-v1"
    pair_cover = manifest["schema"] in {
        "object-selection-pair-cover-v1",
        "object-selection-pair-cover-balanced-v1",
        GRID3_SCHEMA,
    }
    if len({r["id"] for r in images}) != len(images):
        raise ValueError("Duplicate image identities")
    if len({r["seed"] for r in images}) != len(images):
        raise ValueError("Render seed collision")
    seen_records, split_images = set(), set()
    ontology = manifest.get("ontology")
    if manifest["schema"] == GRID3_SCHEMA:
        validate_grid3_images(manifest)
    elif ontology is not None:
        raise ValueError("Custom ontology requires the grid3 schema")
    train_categories = {c.tuple for c in selection_categories("train", ontology)}
    for split in SPLITS:
        used = set()
        count = (
            manifest["candidate_count"][split]
            if full_choice
            else (manifest["candidate_count"] if pair_cover else 4)
        )
        for row in manifest["splits"][split]:
            if row["id"] in seen_records:
                raise ValueError("Repeated record")
            seen_records.add(row["id"])
            ids = [row["goal"], *row["candidates"]]
            if (
                len(row["candidates"]) != count
                or len(set(ids)) != count + 1
                or not 0 <= row["target"] < count
            ):
                raise ValueError("Goal and candidates must have distinct image identities")
            if any(not images[i]["id"].startswith(split + "/") for i in ids):
                raise ValueError("Image crosses partition")
            goal = tuple(images[row["goal"]]["category"])
            actual = [tuple(images[i]["category"]) for i in row["candidates"]]
            if (
                len(set(actual)) != count
                or actual.count(goal) != 1
                or actual[row["target"]] != goal
            ):
                raise ValueError("Target must be the unique exact match")
            if tuple(row["factors"]) != goal:
                raise ValueError("Oracle sidecar disagrees")
            if split != "test_ood" and any(
                tuple(images[i]["category"]) not in train_categories for i in ids
            ):
                raise ValueError("Held-out category leaked into ID allocation")
            if split == "test_ood" and goal in train_categories:
                raise ValueError("OOD target is not held out")
            used.update(ids)
        if used & split_images:
            raise ValueError("Image family crosses partitions")
        split_images.update(used)
    if full_choice:
        from .full_choice import validate_full_choice

        validate_full_choice(manifest)
    if pair_cover:
        from .pair_cover import validate_pair_cover

        validate_pair_cover(manifest)


def _render(row):
    from language_regularisation.environments.manipulation.rendering import render_exemplar

    if "render_category" in row:
        return render_exemplar(
            Category(*row["render_category"]), row["seed"], diameters=row["diameters"]
        )
    return render_exemplar(Category(*row["category"]), row["seed"])


def generate(
    output, *, workers=8, seed=231026, views=(24, 8, 8, 8, 8), episodes=(200, 40, 20, 20, 140)
):
    return render_manifest(output, declare(seed, views, episodes), workers=workers)


def render_manifest(output, manifest, *, workers=8):
    """Render a validated declaration into a fresh, checksum-bound image bank."""
    import shutil

    from .run import ROOT, sources

    validate_declaration(manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    manifest["source_hashes"] = sources()
    write_json(output / "manifest.json", manifest)
    bank = np.lib.format.open_memmap(
        output / "images.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(manifest["images"]), 128, 128, 3),
    )
    try:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as executor:
            for i, rgb in enumerate(executor.map(_render, manifest["images"], chunksize=8)):
                bank[i] = rgb
                if (i + 1) % 128 == 0:
                    bank.flush()
                    write_json(output / "progress.json", {"rendered": i + 1, "total": len(bank)})
        bank.flush()
        for relative, expected in manifest["source_hashes"].items():
            destination = output / "sources" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, destination)
            if digest(destination) != expected:
                raise ValueError("Source changed during rendering")
        write_json(
            output / "complete.json",
            {
                "manifest_sha256": digest(output / "manifest.json"),
                "images_sha256": digest(output / "images.npy"),
                "images": len(bank),
                "records": {k: len(v) for k, v in manifest["splits"].items()},
            },
        )
    except BaseException as exc:
        write_json(output / "interrupted.json", {"error": repr(exc), "retained": True})
        raise


class SelectionRecords:
    def __init__(self, bank, rows, partition):
        self.bank, self.rows, self.partition = bank, rows, partition
        self.record_ids = tuple(r["id"] for r in rows)
        self.task_ids = tuple(r["task"] for r in rows)
        # Canonical labelled candidates, independent of permutation or goal rendition.
        self.example_ids = tuple(
            hashlib.sha256(
                json.dumps([sorted(r["candidates"]), r["candidates"][r["target"]]]).encode()
            ).hexdigest()
            for r in rows
        )
        self.goal = torch.tensor([r["goal"] for r in rows], device=bank.device)
        self.candidates = torch.tensor([r["candidates"] for r in rows], device=bank.device)
        self.target = torch.tensor([r["target"] for r in rows], device=bank.device)
        self.factors = torch.tensor([r["factors"] for r in rows], device=bank.device)

    def __len__(self):
        return len(self.rows)

    def batch(self, indices, device="cpu"):
        if isinstance(indices, torch.Tensor):
            indices = indices.to(self.bank.device)
        return {
            "goal": self.bank[self.goal[indices]].to(device),
            "candidates": self.bank[self.candidates[indices]].to(device),
            "target": self.target[indices].to(device),
            "factors": self.factors[indices].to(device),
        }

    def subset(self, indices):
        return IndexedRecords(self, tuple(map(int, indices)))

    def assert_inner(self):
        if self.partition != "train_fit" or len(set(self.task_ids)) < 2:
            raise ValueError("Inner learning requires multi-task train_fit")


def load(output, device="cpu", *, final=False):
    output = Path(output)
    complete = json.loads((output / "complete.json").read_text())
    for filename, key in (("manifest.json", "manifest_sha256"), ("images.npy", "images_sha256")):
        if digest(output / filename) != complete[key]:
            raise ValueError("Dataset checksum mismatch")
    manifest = json.loads((output / "manifest.json").read_text())
    validate_declaration(manifest)
    bank = torch.from_numpy(np.load(output / "images.npy")).permute(0, 3, 1, 2).to(device)
    allowed = SPLITS if final else SPLITS[:3]
    return {split: SelectionRecords(bank, manifest["splits"][split], split) for split in allowed}
