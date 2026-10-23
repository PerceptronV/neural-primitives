from collections import Counter
from itertools import islice

from language_regularisation.data.sequence import (
    NormalForm,
    SequenceSource,
    enumerate_normal_forms,
    library,
)


def test_exact_semantics_and_noncommutation():
    x = tuple(range(20))
    ops = library()
    assert len(ops) == 23
    assert ops["R1"](x) == x[1:] + x[:1]
    assert ops["V"](x) == tuple(reversed(x))
    assert ops["P"](x) == (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18)
    assert ops["E"](x) == tuple(range(0, 20, 2)) + tuple(range(1, 20, 2))
    assert ops["H"](x) == (4, 3, 2, 1, 0) + x[5:]
    assert ops["T"](x) == x[:15] + (19, 18, 17, 16, 15)
    assert ops["I9"]((99,) * 20) == (8,) * 20
    assert ops["V"].after(ops["R1"])(x) == ops["V"](ops["R1"](x))
    assert ops["V"].after(ops["R1"]) != ops["R1"].after(ops["V"])


def test_bfs_has_minimal_depth_and_identity_is_zero():
    forms = enumerate_normal_forms()
    assert forms[NormalForm()][0] == 0
    assert {depth for depth, _ in forms.values()} == set(range(5))
    for form, (depth, witness) in forms.items():
        current = NormalForm()
        for operation in witness:
            current = library()[operation].after(current)
        assert current == form
        assert len(witness) == depth
        if depth < 4:
            for operation in library().values():
                assert forms[operation.after(form)][0] <= depth + 1
    assert forms[library()["V"].after(library()["V"])][0] == 0
    assert forms[library()["R1"].after(library()["R1"])][0] == 1


def test_balanced_splits_and_determinism():
    for split in ("SHIFT-L", "SHIFT-P", "COMPOSE"):
        source = SequenceSource(split)
        first = list(islice(source.candidates("test_ood"), 30))
        assert first == list(islice(source.candidates("test_ood"), 30))
        train = list(islice(source.candidates("train_fit"), 30))
        assert {m.canonical_source for _, m in train}.isdisjoint(
            m.canonical_source for _, m in first
        )
        if split == "COMPOSE":
            assert Counter(m.attributes["minimum_depth"] for _, m in first) == {2: 10, 3: 10, 4: 10}
