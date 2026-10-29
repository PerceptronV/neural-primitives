"""Guard the separate 23-ID/4-OOD ontology and every allocated render."""

import copy
import json
from collections import Counter
from itertools import combinations, product

import pytest

from experiments.object_selection.data import SPLITS, validate_declaration
from experiments.object_selection.grid3 import DEFAULT_CONFIG, declare
from experiments.object_selection.ontology import (
    GRID3_SCHEMA,
    grid3_definition,
    selection_categories,
)
from experiments.object_selection.pair_cover import required_pairs


@pytest.fixture(scope="module")
def manifest():
    config = json.loads(DEFAULT_CONFIG.read_text())
    return declare({**config, "views": [2] * 5, "min_fit_labels": 0, "greedy_restarts": 2})


def test_grid3_exact_factor_levels_and_corner_geometry():
    ontology = grid3_definition()
    assert ontology["shape"] == ["sphere", "tetrahedron", "cube"]
    assert ontology["colour"] == ["red", "green", "blue"]
    assert ontology["size"] == ["small", "medium", "large"]
    assert ontology["diameters_metres"] == [0.035, 0.050, 0.065]
    all_categories = {c.tuple for c in selection_categories("all", ontology)}
    train = {c.tuple for c in selection_categories("train", ontology)}
    held_out = {c.tuple for c in selection_categories("ood", ontology)}
    assert all_categories == set(product(range(3), repeat=3))
    assert held_out == {(2, 2, 2), (2, 2, 1), (1, 2, 2), (2, 1, 2)}
    assert train.isdisjoint(held_out) and train | held_out == all_categories
    assert len(train) == 23 and len(held_out) == 4
    for neighbour in held_out - {(2, 2, 2)}:
        assert sum(abs(a - b) for a, b in zip(neighbour, (2, 2, 2))) == 1
    assert all({c[axis] for c in train} == {0, 1, 2} for axis in range(3))
    # Legacy/robotics ontology stays 64/56/8; no reinterpretation of old manifests.
    assert [len(selection_categories(s)) for s in ("all", "train", "ood")] == [64, 56, 8]


def test_grid3_balanced_complete_pairs_and_no_ood_pixels_in_id(manifest):
    assert manifest["schema"] == GRID3_SCHEMA
    ontology = manifest["ontology"]
    images = manifest["images"]
    for split in SPLITS:
        pool = {
            c.tuple
            for c in selection_categories("all" if split == "test_ood" else "train", ontology)
        }
        targets = {
            c.tuple
            for c in selection_categories("ood" if split == "test_ood" else "train", ontology)
        }
        allocation = [im for im in images if im["id"].startswith(split + "/")]
        assert {tuple(im["category"]) for im in allocation} == pool
        counts = Counter(tuple(r["factors"]) for r in manifest["splits"][split])
        assert set(counts) == targets and len(set(counts.values())) == 1
        covered = set()
        for row in manifest["splits"][split]:
            board = sorted(tuple(images[i]["category"]) for i in row["candidates"])
            covered.update(combinations(board, 2))
            assert len(board) == 7
        assert required_pairs(pool, targets) <= covered
    validate_declaration(json.loads(json.dumps(manifest)))


def test_grid3_dense_sidecars_map_to_real_renderer_colours_and_sizes(manifest):
    from language_regularisation.data.manipulation.categories import COLOURS, SHAPES

    for image in manifest["images"]:
        colour, size, shape = image["category"]
        render_colour, render_size, render_shape = image["render_category"]
        assert render_colour == (0, 3, 1)[colour]
        assert (render_size, render_shape) == (size, shape)
        assert SHAPES[render_shape] == ("sphere", "tetrahedron", "cube")[shape]
        assert image["diameters"][size] == (0.035, 0.050, 0.065)[size]
        rgb = COLOURS[render_colour][:3]
        assert rgb[colour] == max(rgb)  # red, green, blue match the dense factor ID.


@pytest.mark.parametrize(
    "corruption", ["extra_ood_image", "colour", "diameter", "holdout", "missing_ontology"]
)
def test_grid3_rejects_foreign_or_reinterpreted_images_even_if_unused(manifest, corruption):
    altered = copy.deepcopy(manifest)
    if corruption == "extra_ood_image":
        altered["images"].append(
            {"id": "train_fit/goal/foreign/0", "seed": -1, "category": (2, 2, 2)}
        )
    elif corruption == "colour":
        altered["images"][0]["render_category"] = (2, 0, 0)
    elif corruption == "diameter":
        altered["images"][0]["diameters"] = [0.035, 0.045, 0.055]
    elif corruption == "holdout":
        altered["ontology"]["ood_factors"].pop()
    else:
        del altered["ontology"]
    with pytest.raises(ValueError, match="[Gg]rid3|ontology"):
        validate_declaration(altered)


def test_grid3_model_and_loader_keep_factor_sidecars_out_of_learned_inputs(manifest, tmp_path):
    import numpy as np
    import torch

    from experiments.object_selection.data import digest, load
    from experiments.object_selection.model import (
        SelectionAdapter,
        SelectionConsumer,
        SelectionProducer,
    )

    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    # Synthetic pixels exercise loader/model plumbing only; real-render validation is separate.
    np.save(tmp_path / "images.npy", np.zeros((len(manifest["images"]), 32, 32, 3), dtype=np.uint8))
    (tmp_path / "complete.json").write_text(
        json.dumps(
            {
                "manifest_sha256": digest(tmp_path / "manifest.json"),
                "images_sha256": digest(tmp_path / "images.npy"),
            }
        )
    )
    data = load(tmp_path)
    assert set(data) == set(SPLITS[:3])
    batch = data["train_fit"].batch([0, 1])
    p, c, adapter = SelectionProducer(), SelectionConsumer(), SelectionAdapter()
    prediction = adapter.predict(c, batch, adapter.produce(p, batch))
    loss = adapter.loss(prediction, batch)
    other = {**batch, "factors": torch.full_like(batch["factors"], -100)}
    other_prediction = adapter.predict(c, other, adapter.produce(p, other))
    assert torch.equal(prediction, other_prediction)
    loss.backward()
    assert any(t.grad is not None and torch.isfinite(t.grad).all() for t in p.parameters())
