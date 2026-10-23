"""Strict composition scenes. Metadata here is never a learned-policy input."""

import hashlib
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from .categories import DIAMETERS, Category, categories, in_corner, vertices


@dataclass(frozen=True)
class ObjectSpec:
    category: Category
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]  # MuJoCo wxyz


@dataclass(frozen=True)
class SceneSpec:
    objects: tuple[ObjectSpec, ...]
    target: Category
    split: str
    family_id: str
    seed: int
    placement_rejections: int = 0
    corner: tuple = ((2, 3), (2, 3), (2, 3))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        objects = tuple(
            ObjectSpec(Category(**o["category"]), tuple(o["position"]), tuple(o["quaternion"]))
            for o in value["objects"]
        )
        return cls(
            objects,
            Category(**value["target"]),
            value["split"],
            value["family_id"],
            value["seed"],
            value.get("placement_rejections", 0),
            tuple(tuple(a) for a in value.get("corner", ((2, 3), (2, 3), (2, 3)))),
        ).validate()

    @property
    def target_index(self):
        found = [i for i, o in enumerate(self.objects) if o.category == self.target]
        if len(found) != 1:
            raise ValueError("Target category must occur exactly once")
        return found[0]

    def validate(self):
        if self.split not in {"train", "val_id", "test_id", "ood", "test_ood", "ood_hard"}:
            raise ValueError("Unknown scene split")
        if not self.objects or len(self.objects) > 16:
            raise ValueError("Invalid object count")
        if self.target not in categories(self.split, self.corner):
            raise ValueError("Target outside declared split")
        for obj in self.objects:
            if (
                len(obj.position) != 3
                or len(obj.quaternion) != 4
                or not np.isfinite([*obj.position, *obj.quaternion]).all()
            ):
                raise ValueError("Invalid physical pose")
            if not np.isclose(np.linalg.norm(obj.quaternion), 1, atol=1e-6):
                raise ValueError("Non-unit orientation")
        _ = self.target_index
        if self.split in {"train", "val_id", "test_id"} and any(
            in_corner(o.category, self.corner) for o in self.objects
        ):
            raise ValueError("Held-out category exposure in ID scene")
        if self.split in {"ood", "test_ood"}:
            if not in_corner(self.target, self.corner):
                raise ValueError("OOD scene requires a held-out target")
            if any(
                in_corner(o.category, self.corner)
                for i, o in enumerate(self.objects)
                if i != self.target_index
            ):
                raise ValueError("Primary OOD distractors must be training categories")
        return self

    def with_target(self, category):
        """Paired goal keeps family identity, hence must stay in the same split."""
        return replace(self, target=category).validate()


def stable_orientation(shape, yaw):
    rotation = Rotation.from_euler("z", yaw)
    if shape == 3:
        normal = np.ones(3) / np.sqrt(3)
        tilt, _ = Rotation.align_vectors([[0, 0, 1]], [normal])
        rotation = rotation * tilt
    q = rotation.as_quat()
    return tuple(float(v) for v in [q[3], *q[:3]])


def sample_scene(
    seed,
    split="train",
    target=None,
    count=None,
    diameters=DIAMETERS,
    corner=((2, 3), (2, 3), (2, 3)),
    max_placement_attempts=2000,
):
    rng = np.random.default_rng(seed)
    allowed = categories(split, corner)
    target = target or allowed[int(rng.integers(len(allowed)))]
    if target not in allowed:
        raise ValueError("Target does not belong to requested split")
    count = int(rng.integers(2, 9)) if count is None else int(count)
    if not 1 <= count <= 16:
        raise ValueError("Object count outside declared supported range")
    distractor_pool = categories("all" if split == "ood_hard" else "train", corner)
    distractor_pool = [c for c in distractor_pool if c != target]
    cats = [target]
    axes = list(rng.permutation(3))
    hard = count >= 4 and rng.random() < 0.5
    alternatives = []
    for axis in axes:
        candidates = [
            c
            for c in distractor_pool
            if sum(a != b for a, b in zip(c.tuple, target.tuple)) == 1
            and c.tuple[axis] != target.tuple[axis]
        ]
        if candidates:
            alternatives.append(candidates[int(rng.integers(len(candidates)))])
    if hard:
        cats.extend(alternatives[:3])
    elif count < 4 and alternatives:
        cats.extend(alternatives[: count - 1])
    while len(cats) < count:
        cats.append(distractor_pool[int(rng.integers(len(distractor_pool)))])
    rng.shuffle(cats)  # generation/order cannot identify the target
    placed = []
    rejections = 0
    for cat in cats:
        radius = diameters[cat.size] / 2
        for _ in range(max_placement_attempts):
            xy = rng.uniform([0.27, -0.17], [0.49, 0.17])
            if all(
                np.linalg.norm(xy - np.array(o.position[:2]))
                > radius + diameters[o.category.size] / 2 + 0.012
                for o in placed
            ):
                break
            rejections += 1
        else:
            raise RuntimeError(
                f"Placement exhausted: seed={seed}, count={count}, rejected={rejections}"
            )
        quat = stable_orientation(cat.shape, float(rng.uniform(-np.pi, np.pi)))
        if cat.shape == 0:
            height = radius
        else:
            rot = Rotation.from_quat([*quat[1:], quat[0]])
            height = -float(rot.apply(vertices(cat.shape, diameters[cat.size]))[:, 2].min())
        placed.append(ObjectSpec(cat, (*map(float, xy), height + 0.001), quat))
    # Same seed is one family even if a caller accidentally requests another split.
    family = hashlib.sha256(f"manipulation-v1:{seed}".encode()).hexdigest()[:24]
    return SceneSpec(tuple(placed), target, split, family, int(seed), rejections, corner).validate()
