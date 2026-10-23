import hashlib
from pathlib import Path


def test_original_proposal_is_preserved_byte_for_byte():
    spec = (Path(__file__).parents[2] / "SPEC.md").read_bytes()
    original = spec.split(b"\n\n---\n\n# Implementation pre-registration:")[0]
    expected = spec.split(b"Source SHA-256: `")[1].split(b"`")[0].decode()
    assert hashlib.sha256(original).hexdigest() == expected
