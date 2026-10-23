import json
from itertools import islice

import pytest

from language_regularisation.data.deepcoder import canonicalise, execute
from language_regularisation.data.deepcoder.generator import sample_tasks
from language_regularisation.data.deepcoder.probes import semantic_fingerprint, typed_probes
from language_regularisation.data.deepcoder.semantics import dsl
from language_regularisation.data.randomness import isolated_random


def run(op, inputs, variables=None):
    variables = variables or [f"x{i}" for i in range(len(inputs))]
    source = " | ".join([f"{v} = INPUT" for v in variables] + [f"x9 = {op}"])
    return execute(source, inputs)


@pytest.mark.parametrize(
    "op, inputs, expected",
    [
        ("Head x0", ((3, 1),), 3),
        ("Last x0", ((3, 1),), 1),
        ("Take x0 x1", (-1, (3, 1, 2)), (3, 1)),
        ("Drop x0 x1", (-1, (3, 1, 2)), (2,)),
        ("Access x0 x1", (-1, (3, 1)), None),
        ("Minimum x0", ((3, 1),), 1),
        ("Maximum x0", ((3, 1),), 3),
        ("Reverse x0", ((3, 1),), (1, 3)),
        ("Sort x0", ((3, 1),), (1, 3)),
        ("Sum x0", ((),), 0),
        ("Map (/2) x0", ((-3, 3),), (-2, 1)),
        ("Filter (>0) x0", ((-1, 0, 1),), (1,)),
        ("Count (%2==1) x0", ((-3, 0, 2),), 1),
        ("ZipWith (+) x0 x1", ((1, 2, 3), (4,)), (5,)),
        ("Scanl1 (-) x0", ((4, 2, 3),), (4, 2, -1)),
        ("Scanl1 (+) x0", ((),), ()),
        ("Head x0", ((),), None),
        ("Map (*2) x0", ((26,),), None),
    ],
)
def test_pinned_semantics(op, inputs, expected):
    assert run(op, inputs) == expected


def test_intermediate_overflow_does_not_clip_or_recover():
    assert execute("x0 = INPUT | x1 = Map (*2) x0 | x2 = Map (/2) x1", ((30,),)) is None


def test_source_canonicalisation_preserves_input_order():
    a = "x8 = INPUT | x3 = INPUT | x7 = ZipWith (-) x8 x3"
    b = "x0 = INPUT | x1 = INPUT | x2 = ZipWith (-) x0 x1"
    assert canonicalise(a) == b
    assert canonicalise("x8 = INPUT | x3 = INPUT | x7 = ZipWith (-) x3 x8") != b


def test_semantic_probes_distinguish_invalid_and_valid_behaviour():
    for signature in [("list",), ("int", "list"), ("list", "int"), ("list", "list")]:
        probes = typed_probes(tuple(signature))
        assert len(probes) == len(set(probes)) == 256
    reverse_twice = "x0 = INPUT | x1 = Reverse x0 | x2 = Reverse x1"
    identity = "x0 = INPUT"
    assert semantic_fingerprint(reverse_twice, ("list",)) == semantic_fingerprint(
        identity, ("list",)
    )
    assert semantic_fingerprint(identity, ("list",)) != semantic_fingerprint(
        "x0 = INPUT | x1 = Head x0", ("list",)
    )


def test_scanl1_enrichment_matches_writer_quota(monkeypatch):
    from language_regularisation.data.deepcoder import generator

    base_program = dsl.Program.from_str("x0 = INPUT | x1 = Reverse x0")
    monkeypatch.setattr(generator.random, "randint", lambda a, b: 1)
    monkeypatch.setattr(generator.old_sample_random, "random_new_variable", lambda *a, **k: "x0")
    monkeypatch.setattr(
        generator.old_sample_random, "random_inputs", lambda **k: [[[i, i + 1]] for i in range(6)]
    )
    monkeypatch.setattr(
        generator.sample_random, "sample_programs_experiment", lambda **k: [base_program] * 16
    )
    isolated = dsl.ProgramTask(dsl.Program.from_str("x0 = INPUT | x1 = Scanl1 (+) x0"), [])
    monkeypatch.setattr(generator.old_sample_random, "random_task", lambda **k: isolated)
    with isolated_random(42):
        tasks = sample_tasks("COMPOSE_NEW_OP", True, 16)
    assert len(tasks) == 16
    assert sum(t.program.statements[0].operation.token == "Scanl1" for t in tasks) == 4


def test_id_test_uses_training_side_sampler(monkeypatch):
    from language_regularisation.data.deepcoder import generator

    called = []
    source = generator.DeepCoderSource("SWITCH_CONCEPT_ORDER")

    def capture(experiment, is_train, num_programs, **kwargs):
        called.append(is_train)
        raise RuntimeError("captured")

    monkeypatch.setattr(generator, "sample_tasks", capture)
    with pytest.raises(RuntimeError, match="captured"):
        next(source.candidates("test_id"))
    with pytest.raises(RuntimeError, match="captured"):
        next(source.candidates("test_ood"))
    assert called == [True, False]


def test_structural_rules_reject_the_opposite_split():
    from language_regularisation.data.deepcoder.structure import belongs_to_structure

    higher_then_first = "x0 = INPUT | x1 = Filter (>0) x0 | x2 = Reverse x1"
    first_then_higher = "x0 = INPUT | x1 = Reverse x0 | x2 = Filter (>0) x1"
    assert belongs_to_structure(higher_then_first, "SWITCH_CONCEPT_ORDER", True)
    assert not belongs_to_structure(first_then_higher, "SWITCH_CONCEPT_ORDER", True)
    assert belongs_to_structure(first_then_higher, "SWITCH_CONCEPT_ORDER", False)
    isolated = "x0 = INPUT | x1 = Scanl1 (+) x0"
    composed = isolated + " | x2 = Reverse x1"
    assert belongs_to_structure(isolated, "COMPOSE_NEW_OP", True)
    assert not belongs_to_structure(composed, "COMPOSE_NEW_OP", True)
    assert belongs_to_structure(composed, "COMPOSE_NEW_OP", False)
    assert not belongs_to_structure(isolated, "ADD_OP_FUNCTIONALITY", True)
    assert belongs_to_structure(isolated, "ADD_OP_FUNCTIONALITY", False)
    assert belongs_to_structure(isolated.replace("(+)", "(-)"), "ADD_OP_FUNCTIONALITY", True)


def test_published_folds_are_deterministic_and_unchanged(tmp_path, monkeypatch):
    import hashlib

    from language_regularisation.data.deepcoder.published import PUBLISHED_SHA256, published_folds

    records = [
        {
            "index": i,
            "inputs": ["x0 = [ 1 2 ]", "x0 = [ 3 4 ]", "x0 = [ 5 6 ]"],
            "outputs": ["[ 2 1 ]", "[ 4 3 ]", "[ 6 5 ]"],
            "program": "x0 = INPUT | x1 = Reverse x0",
        }
        for i in range(1000)
    ]
    path = tmp_path / "NONE.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    original = path.read_bytes()
    monkeypatch.setitem(PUBLISHED_SHA256, "NONE", hashlib.sha256(original).hexdigest())
    for support_count in (1, 2):
        folds = list(published_folds(path, "NONE", support_count))
        assert len(folds) == 3000
        assert folds[:3] == list(islice(published_folds(path, "NONE", support_count), 3))
        assert len({e.query[0].x for e, _ in folds[:3]}) == 3
        assert all(len(e.support) == support_count for e, _ in folds)
        assert all(m.attributes["reset_search_required"] for _, m in folds)
    assert path.read_bytes() == original
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        next(published_folds(path, "NONE"))


def test_undersized_upstream_batches_are_discarded(monkeypatch):
    from language_regularisation.data.deepcoder import generator

    calls = []
    task = ("x0 = INPUT | x1 = Reverse x0", [[1, 2]], 1, False)

    def sampled(seed, experiment, is_train, num_programs, canonical_variable_order):
        calls.append((is_train, canonical_variable_order))
        return [task] * (3 if len(calls) == 1 else 4)

    monkeypatch.setattr(generator, "_seeded_tasks", sampled)
    source = generator.DeepCoderSource("NONE", programs_per_search=4)
    _episode, metadata = next(source.candidates("test_id"))
    assert metadata.attributes["source_search"] == 1
    assert source.counters["discarded_source_tasks"] == 3
    assert source.counters["undersized_search"] == 1
    assert calls == [(True, True), (True, True)]
