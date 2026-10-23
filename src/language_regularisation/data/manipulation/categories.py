"""Evaluator-only factor ontology and equal circumscribed-diameter geometry."""

from dataclasses import dataclass
from itertools import product

import numpy as np

SHAPES = ("sphere", "tetrahedron", "cube", "octahedron")
COLOURS = (
    (0.85, 0.12, 0.10, 1),
    (0.10, 0.55, 0.90, 1),
    (0.95, 0.72, 0.08, 1),
    (0.20, 0.72, 0.28, 1),
)
DIAMETERS = (0.035, 0.045, 0.055, 0.065)  # metres; calibration candidates, not a physical guarantee


@dataclass(frozen=True, order=True)
class Category:
    colour: int
    size: int
    shape: int

    def __post_init__(self):
        if any(type(x) is not int or not 0 <= x < 4 for x in self.tuple):
            raise ValueError("Each category factor must be an integer in [0, 3]")

    @property
    def tuple(self):
        return (self.colour, self.size, self.shape)

    @property
    def identifier(self):
        return f"c{self.colour}s{self.size}h{self.shape}"


def in_corner(category, corner=((2, 3), (2, 3), (2, 3))):
    return all(x in axis for x, axis in zip(category.tuple, corner))


def categories(split="train", corner=((2, 3), (2, 3), (2, 3))):
    all_categories = [Category(*p) for p in product(range(4), repeat=3)]
    if split == "all":
        return all_categories
    if split not in {"train", "val_id", "test_id", "ood", "test_ood", "ood_hard"}:
        raise ValueError(f"Unknown category split {split}")
    ood = split in {"ood", "test_ood", "ood_hard"}
    return [c for c in all_categories if in_corner(c, corner) == ood]


def vertices(shape, diameter):
    """Canonical regular polyhedra; every vertex lies on the enclosing sphere."""
    radius = float(diameter) / 2
    if radius <= 0:
        raise ValueError("Diameter must be positive")
    if shape == 1:
        points = np.array(
            [[0, 0, 1]]
            + [
                [np.sqrt(8) / 3 * np.cos(a), np.sqrt(8) / 3 * np.sin(a), -1 / 3]
                for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)
            ]
        )
    elif shape == 2:
        points = np.array(list(product((-1, 1), repeat=3))) / np.sqrt(3)
    elif shape == 3:
        points = np.concatenate((np.eye(3), -np.eye(3)))
    else:
        raise ValueError("Sphere geometry uses a radius rather than vertices")
    return points * radius
