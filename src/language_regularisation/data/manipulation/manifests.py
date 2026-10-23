"""Declare complete scene families and final tests before any collection or fitting."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .categories import categories
from .scenes import SceneSpec, sample_scene

SPLITS = ("train", "val_id", "test_id", "test_ood", "ood_hard")


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            {k: v for k, v in value.items() if k != "sha256"}, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def prepare_manifest(path, counts=None, seed=10000000, config=None, paired_fraction=0.25):
    from language_regularisation.environments.manipulation import PhysicsConfig

    config = config or PhysicsConfig()
    counts = counts or dict(zip(SPLITS, (5600, 560, 560, 80, 80)))
    if set(counts) != set(SPLITS) or any(not 0 < int(v) < 1000000 for v in counts.values()):
        raise ValueError("Declare positive counts for all five train/validation/final-test splits")
    result = {
        "schema": "manipulation-scenes-v1",
        "seed": seed,
        "physics": asdict(config),
        "splits": {},
        "paired_fraction": paired_fraction,
    }
    for index, split in enumerate(SPLITS):
        rng = np.random.default_rng(seed + index)
        pool = categories(split)
        targets = []
        records = []
        while len(targets) < counts[split]:
            targets.extend(pool[i] for i in rng.permutation(len(pool)))
        for i, target in enumerate(targets[: counts[split]]):
            family_seed = seed + index * 1000000 + i
            scene = sample_scene(family_seed, split, target, diameters=config.diameters)
            goals = [scene]
            if split in {"train", "val_id", "test_id"} and rng.random() < paired_fraction:
                occurrences = Counter(o.category for o in scene.objects)
                alternatives = [c for c, n in occurrences.items() if n == 1 and c != target]
                if alternatives:
                    goals.append(
                        scene.with_target(alternatives[int(rng.integers(len(alternatives)))])
                    )
            for goal_index, goal in enumerate(goals):
                records.append(
                    {
                        "scene": goal.to_dict(),
                        "exemplar_seed": family_seed + 100000000 + goal_index,
                        "paired_goal": goal_index > 0,
                        "record_id": f"{goal.family_id}:{goal_index}",
                    }
                )
        result["splits"][split] = records
    result = json.loads(json.dumps(result))
    result["sha256"] = _digest(result)
    validate_manifest(result)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    return result


def validate_manifest(value):
    if value.get("schema") != "manipulation-scenes-v1" or value.get("sha256") != _digest(value):
        raise ValueError("Manifest identity mismatch")
    if set(value["splits"]) != set(SPLITS):
        raise ValueError("Final test manifests must be declared alongside training")
    owners = {}
    identifiers = set()
    for split, records in value["splits"].items():
        if not records:
            raise ValueError("Every declared split must contain scenes")
        for row in records:
            scene = SceneSpec.from_dict(row["scene"])
            if scene.split != split:
                raise ValueError("Scene assigned to another split")
            if scene.family_id in owners and owners[scene.family_id] != split:
                raise ValueError("Scene family crosses partitions")
            owners[scene.family_id] = split
            if row["record_id"] in identifiers:
                raise ValueError("Duplicate scene-goal identity")
            identifiers.add(row["record_id"])
    return value


def load_manifest(path):
    return validate_manifest(json.loads(Path(path).read_text()))
