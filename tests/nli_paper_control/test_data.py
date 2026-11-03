import json

import numpy as np
import pytest

from experiments.nli_paper_control.data import (
    ORDER,
    generate,
    learner_arrays,
    verify,
    verify_disjoint,
)
from language_regularisation.data.sequence.semantics import NormalForm


def test_final_first_reproducibility_and_exact_semantics(tmp_path):
    counts = {p: 17 for p in ORDER}
    a, b = tmp_path / "a", tmp_path / "b"
    ma, mb = generate(a, counts, 99), generate(b, counts, 99)
    assert ma["generation_order"] == list(ORDER)
    assert ma["checksums"] == mb["checksums"]
    assert verify(a)["audit"]["cross_partition_collisions"] == 0
    functions = json.loads((a / "functions.evaluator.json").read_text())
    for partition in ORDER:
        arrays = learner_arrays(a, partition)
        assert set(arrays) == {"x", "y"}
        ids = np.load(a / f"{partition}.evaluator.npy")
        for index, function_id in enumerate(ids):
            permutation, increment = json.loads(functions[int(function_id)]["canonical_source"])
            function = NormalForm(tuple(permutation), increment)
            for x, y in zip(arrays["x"][index].tolist(), arrays["y"][index].tolist()):
                assert function(x) == tuple(y)
            depth = functions[int(function_id)]["minimum_depth"]
            assert depth in ({2, 3, 4} if partition == "test_ood" else {1})


def test_cross_partition_overlap_is_rejected(tmp_path):
    counts = {p: 3 for p in ORDER}
    generate(tmp_path / "data", counts, 2)
    root = tmp_path / "data"
    x = np.load(root / "val_id.x.npy")
    ids = np.load(root / "val_id.evaluator.npy")
    tx = np.load(root / "train_fit.x.npy")
    ti = np.load(root / "train_fit.evaluator.npy")
    tx[0, 0], ti[0] = x[0, 0], ids[0]
    np.save(root / "train_fit.x.npy", tx)
    np.save(root / "train_fit.evaluator.npy", ti)
    with pytest.raises(ValueError, match="collision"):
        verify_disjoint(root, counts)
    with pytest.raises(ValueError, match="checksum"):
        verify(root)
