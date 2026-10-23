"""Auditable demonstrations and physical-expert calibration, retaining all failures."""

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from language_regularisation.data.manipulation import Category, SceneSpec, categories, sample_scene
from language_regularisation.environments.manipulation import (
    PhysicsConfig,
    ScriptedGraspExpert,
    YAMEnvironment,
    render_exemplar,
)

from .provenance import freeze_sources


def calibrate(output, trials=3, seed=100000, config=None):
    config = config or PhysicsConfig()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source_hash = freeze_sources(output)
    records = []
    expert = ScriptedGraspExpert()
    for shape in range(4):
        for size in range(4):
            category = Category(
                0, size, shape
            )  # all calibration categories are training categories
            for trial in range(trials):
                scene = sample_scene(
                    seed + shape * 1000 + size * 100 + trial,
                    target=category,
                    count=1,
                    diameters=config.diameters,
                )
                # Accessible separated calibration, with varied reachable horizontal placements.
                rng = np.random.default_rng(scene.seed)
                object_ = replace(
                    scene.objects[0],
                    position=(
                        float(rng.uniform(0.32, 0.42)),
                        float(rng.uniform(-0.07, 0.07)),
                        scene.objects[0].position[2],
                    ),
                )
                scene = replace(scene, objects=(object_,))
                with YAMEnvironment(scene, config, render=False) as world:
                    record = expert.run(world, record=False)
                record["source_manifest_sha256"] = source_hash
                records.append(record)
                with (output / "trials.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
                print(
                    f"{category.identifier} trial {trial}: {record['success']} {record['planning_failure'] or ''}",
                    flush=True,
                )
    cells = {}
    for record in records:
        _, s, h = record["category"]
        key = f"s{s}h{h}"
        cell = cells.setdefault(key, {"successes": 0, "trials": 0})
        cell["successes"] += int(record["success"])
        cell["trials"] += 1
    result = {
        "kind": "physical_calibration_diagnostic",
        "cells": cells,
        "trials": len(records),
        "all_shape_size_cells_successful": all(
            c["successes"] == c["trials"] for c in cells.values()
        ),
        "scope": "separated single-object training-category scenes; not a clutter or student gate",
        "failures": [r for r in records if not r["success"]],
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def collect_corpus(
    output, attempts=56, split="train", seed=200000, count=None, config=None, paired_fraction=0.25
):
    """Attempts are fixed before filtering. Failure artefacts and rates are retained."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = config or PhysicsConfig()
    source_hash = freeze_sources(output)
    expert = ScriptedGraspExpert()
    rng = np.random.default_rng(seed)
    targets = categories(split)
    schedule = []
    while len(schedule) < attempts:
        schedule.extend([targets[i] for i in rng.permutation(len(targets))])
    records = []
    for attempt, target in enumerate(schedule[:attempts]):
        family_seed = seed + attempt
        scene = sample_scene(family_seed, split, target, count, diameters=config.diameters)
        goals = [scene]
        if split in {"train", "val_id", "test_id"} and rng.random() < paired_fraction:
            counts = Counter(o.category for o in scene.objects)
            alternatives = [c for c, n in counts.items() if n == 1 and c != target]
            if alternatives:
                goals.append(scene.with_target(alternatives[int(rng.integers(len(alternatives)))]))
        for goal_index, goal in enumerate(goals):
            exemplar = render_exemplar(
                goal.target, seed=family_seed + 100000000 + goal_index, diameters=config.diameters
            )
            with YAMEnvironment(goal, config) as world:
                record = expert.collect(world, exemplar)
            episode = record.pop("episode", None)
            record["paired_goal"] = goal_index > 0
            record["source_manifest_sha256"] = source_hash
            record["exemplar_seed"] = family_seed + 100000000 + goal_index
            if episode is not None:
                episode.metadata["source_manifest_sha256"] = source_hash
                episode.metadata["exemplar_seed"] = record["exemplar_seed"]
            name = f"{attempt:06d}-{goal_index}.npz"
            folder = "episodes" if record["success"] else "failures"
            if episode is not None:
                episode.save(output / folder / name)
                record["episode_path"] = f"{folder}/{name}"
                record["episode_sha256"] = hashlib.sha256(
                    (output / folder / name).read_bytes()
                ).hexdigest()
            records.append(record)
            with (output / "attempts.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
    counts = {}
    for record in records:
        key = "-".join(map(str, record["category"]))
        cell = counts.setdefault(key, {"attempts": 0, "successes": 0})
        cell["attempts"] += 1
        cell["successes"] += int(record["success"])
    manifest = {
        "split": split,
        "seed": seed,
        "layout_attempts": attempts,
        "trajectory_attempts": len(records),
        "successful_episodes": sum(int(r["success"]) for r in records),
        "by_category": counts,
        "paired_fraction": paired_fraction,
        "family_ids": sorted({r["family_id"] for r in records}),
        "status": "collected",
        "final_tests_predeclared": False,
        "diagnostic_only": True,
        "physics": records[0]["provenance"] if records else None,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def calibrate_clutter(output, seed=700000, counts=(2, 4, 8), trials=1, config=None):
    """Fixed-budget multi-object check; failures and impossible paths are outcomes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = config or PhysicsConfig()
    source_hash = freeze_sources(output)
    records = []
    expert = ScriptedGraspExpert()
    for count in counts:
        for shape in range(4):
            for size in range(4):
                for trial in range(trials):
                    category = Category(0, size, shape)
                    scene = sample_scene(
                        seed + count * 10000 + shape * 1000 + size * 100 + trial,
                        target=category,
                        count=count,
                        diameters=config.diameters,
                    )
                    with YAMEnvironment(scene, config, render=False) as world:
                        record = expert.run(world)
                    record.update(source_manifest_sha256=source_hash, count=count)
                    records.append(record)
                    with (output / "trials.jsonl").open("a") as f:
                        f.write(json.dumps(record) + "\n")
                    print(
                        f"{count} objects {category.identifier}: {record['success']} {record['planning_failure'] or ''}",
                        flush=True,
                    )
    result = {
        "kind": "clutter_expert_diagnostic",
        "trials": len(records),
        "successes": sum(r["success"] for r in records),
        "by_count": {
            str(n): {
                "trials": sum(r["count"] == n for r in records),
                "successes": sum(r["count"] == n and r["success"] for r in records),
            }
            for n in counts
        },
        "failures": [r for r in records if not r["success"]],
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def collect_planned(output, manifest, split):
    """Collect exactly a predeclared split; all final-test families already exist."""
    from language_regularisation.data.manipulation.manifests import load_manifest

    declaration = load_manifest(manifest)
    if split not in declaration["splits"]:
        raise ValueError("Unknown declared split")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "scene_manifest.json").write_text(json.dumps(declaration, indent=2) + "\n")
    source_hash = freeze_sources(output)
    config = PhysicsConfig(**declaration["physics"])
    expert = ScriptedGraspExpert()
    records = []
    for index, row in enumerate(declaration["splits"][split]):
        scene = SceneSpec.from_dict(row["scene"])
        exemplar = render_exemplar(scene.target, row["exemplar_seed"], config.diameters)
        with YAMEnvironment(scene, config) as world:
            record = expert.collect(world, exemplar)
        episode = record.pop("episode", None)
        record.update(
            paired_goal=row["paired_goal"],
            record_id=row["record_id"],
            exemplar_seed=row["exemplar_seed"],
            source_manifest_sha256=source_hash,
            scene_manifest_sha256=declaration["sha256"],
        )
        if episode is not None:
            episode.metadata.update({k: v for k, v in record.items() if k not in episode.metadata})
            folder = "episodes" if record["success"] else "failures"
            path = output / folder / f"{index:06d}.npz"
            episode.save(path)
            record.update(
                episode_path=str(path.relative_to(output)),
                episode_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        records.append(record)
        with (output / "attempts.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")
    counts = {}
    for record in records:
        key = "-".join(map(str, record["category"]))
        cell = counts.setdefault(key, {"attempts": 0, "successes": 0})
        cell["attempts"] += 1
        cell["successes"] += int(record["success"])
    result = {
        "status": "collected",
        "split": split,
        "scene_manifest_sha256": declaration["sha256"],
        "source_manifest_sha256": source_hash,
        "final_tests_predeclared": True,
        "trajectory_attempts": len(records),
        "successful_episodes": sum(r["success"] for r in records),
        "by_category": counts,
        "family_ids": sorted({r["family_id"] for r in records}),
        "physics": records[0]["provenance"],
    }
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
