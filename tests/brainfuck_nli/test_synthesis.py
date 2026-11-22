import hashlib
import json

import pytest

from experiments.brainfuck_nli.data import InputBytes, program_bank
from experiments.brainfuck_nli.synthesis import (
    MACHINE,
    assess,
    generate,
    probes,
    saturate,
    simulate,
    source,
)


def test_quality_requires_multiple_inputs_and_rejects_copy():
    x = probes(11)
    for term in [(), (1,), ("read",), ("emit", "read"), ("bool",)]:
        assert assess(term, x) is None
    assert assess(("sum",), x) and assess(("sub", "ifemit"), x)


def test_extraction_preserves_byte_tape_io():
    term = (3, "twice", -6, "neg", "neg", "sum", "ifemit", "sub", "emit", "bool", "bool")
    reduced, capped = saturate(term)
    assert not capped and len(source(reduced)) < len(source(term))
    x = probes(23)
    wanted = simulate(term, x)
    for t in (term, reduced):
        for row, expected in zip(x, wanted):
            r = MACHINE.execute(source(t).encode(), InputBytes(row), 32)
            assert r.output[: r.emitted].tobytes() == expected
            assert r.steps < MACHINE.max_steps


def test_requested_count_partition_and_budget(tmp_path):
    out = tmp_path / "complete"
    generate(out, 32, 101, 1000)
    f = out / "programs.json"
    bank = program_bank(str(f), hashlib.sha256(f.read_bytes()).hexdigest())
    assert len(bank["train"]) == 28 and len(bank["validation"]) == 4
    rows = json.loads(f.read_text())
    assert {r["phase"] for r in rows} == {"enum", "rl"}
    for r in rows:
        assert r["fingerprint"] == assess(tuple(r["term"]), probes(102))[0]
    with pytest.raises(RuntimeError, match="budget"):
        generate(tmp_path / "exhausted", 32, 101, 32)
    assert not json.loads((tmp_path / "exhausted/stats.json").read_text())["complete"]
