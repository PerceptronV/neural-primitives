import json

import numpy as np

from experiments.nli_paper_control import data
from language_regularisation.data.sequence import semantics
from scripts import nli_composed_dataset as composed


def test_composed_holdout_uses_exact_functions_at_matched_minimum_depths(tmp_path):
    root = tmp_path / "composed"
    counts = {part: 10 for part in data.ORDER}
    manifest = composed.generate(root, seed=71, counts=counts, chunk=7)
    assert manifest["corpus_id"] == composed.CORPUS
    assert manifest["generation_order"] == list(data.ORDER)
    assert manifest["audit"]["unique_labelled_pairs"] == 260
    assert manifest["audit"]["cross_partition_collisions"] == 0

    catalogue = json.loads((root / "functions.evaluator.json").read_text())
    split = json.loads((root / "composition_split.evaluator.json").read_text())
    pool_ids = {"familiar_ids": set(), "held_out_ids": set()}
    for depth, groups in split.items():
        familiar, held_out = (set(groups[key]) for key in pool_ids)
        assert familiar.isdisjoint(held_out)
        assert familiar | held_out == {f["id"] for f in catalogue if f["minimum_depth"] == int(depth)}
        for key in pool_ids:
            pool_ids[key].update(groups[key])
    primitives = semantics.library()
    for part in data.ORDER:
        summary = manifest["audit"]["partitions"][part]
        assert summary["depth_counts"] == {2: 4, 3: 3, 4: 3}
        ids = np.load(root / f"{part}.evaluator.npy")
        assert set(ids) <= pool_ids["held_out_ids" if part == "test_ood" else "familiar_ids"]
        pairs = data.learner_arrays(root, part)
        assert set(pairs) == {"x", "y"}
        for function_id, xs, ys in zip(ids, pairs["x"].tolist(), pairs["y"].tolist(), strict=True):
            fn = catalogue[function_id]
            assert 2 <= len(fn["witness"]) == fn["minimum_depth"] <= 4
            for x, y in zip(xs, ys, strict=True):
                for name in fn["witness"]:
                    x = primitives[name](x)
                assert tuple(y) == x
