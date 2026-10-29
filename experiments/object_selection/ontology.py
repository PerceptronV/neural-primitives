"""Versioned selection ontologies, independent of the frozen robotics categories."""

from itertools import product

from language_regularisation.common.provenance import seed_for
from language_regularisation.data.manipulation.categories import Category
from language_regularisation.data.manipulation.categories import categories as legacy_categories

GRID3_SCHEMA = "object-selection-grid3-pair-cover-balanced-v1"
GRID3_NAME = "shape-colour-size-3x3x3-corner-adjacent-v1"
# Internal sidecars retain (colour, size, shape); each axis now has dense IDs 0..2.
GRID3_OOD = frozenset({(2, 2, 2), (2, 2, 1), (1, 2, 2), (2, 1, 2)})


def grid3_definition():
    return {
        "name": GRID3_NAME,
        "factor_order": ["colour", "size", "shape"],
        "shape": ["sphere", "tetrahedron", "cube"],
        "colour": ["red", "green", "blue"],
        "size": ["small", "medium", "large"],
        "diameters_metres": [0.035, 0.050, 0.065],
        "renderer_colour_indices": [0, 3, 1],
        "ood_factors": [list(c) for c in sorted(GRID3_OOD)],
        "holdout": "upper corner and its three immediate axis-adjacent cells",
    }


def selection_categories(split="train", ontology=None):
    if ontology is None:
        return legacy_categories(split)
    if ontology != grid3_definition():
        raise ValueError("Unknown or changed selection ontology")
    if split not in {"all", "train", "val_id", "test_id", "ood", "test_ood"}:
        raise ValueError(f"Unknown category split {split}")
    values = [Category(*c) for c in product(range(3), repeat=3)]
    if split == "all":
        return values
    held_out = split in {"ood", "test_ood"}
    return [c for c in values if (c.tuple in GRID3_OOD) == held_out]


def grid3_image_manifest(seed, views):
    from .data import SPLITS

    if len(views) != 5 or any(type(v) is not int or v < 1 for v in views):
        raise ValueError("Five positive integer view budgets required")
    ontology = grid3_definition()
    images = []
    for index in (3, 4, 0, 1, 2):
        split = SPLITS[index]
        pool = selection_categories("all" if split == "test_ood" else "train", ontology)
        for role in ("goal", "candidate"):
            for category in pool:
                for view in range(views[index]):
                    identity = f"{split}/{role}/{category.identifier}/{view}"
                    images.append(
                        {
                            "id": identity,
                            "category": category.tuple,
                            "seed": seed_for("selection-grid3-render", seed, identity),
                            "render_category": (
                                ontology["renderer_colour_indices"][category.colour],
                                category.size,
                                category.shape,
                            ),
                            "diameters": ontology["diameters_metres"],
                        }
                    )
    return {
        "schema": GRID3_SCHEMA,
        "ontology": ontology,
        "seed": seed,
        "views": list(views),
        "images": images,
        "splits": {},
        "renderer": "MuJoCo 3.3.7 render_exemplar, fixed camera, RGB 128x128",
        "target_semantics": "exact colour-size-shape match",
    }


def validate_grid3_images(manifest):
    """Audit even unused renders: no held-out pixels may enter an ID image bank."""
    import json

    if manifest.get("ontology") != grid3_definition():
        raise ValueError("Missing or changed grid3 ontology")
    expected = grid3_image_manifest(manifest["seed"], manifest["views"])["images"]
    if json.dumps(manifest["images"], sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Grid3 render allocation, identity or physical mapping changed")
