"""A finite semantic audit, explicitly not a proof of program equivalence."""

import hashlib
import json
from functools import lru_cache

from ..base import value_from_json
from ..randomness import isolated_random
from ._vendor.exedec.tasks.deepcoder import old_sample_random
from .semantics import execute

PROBE_COUNT = 256
MIN_VALID_PROBES = 16


@lru_cache(maxsize=8)
def typed_probes(signature):
    signature = tuple(signature)
    seed = int.from_bytes(
        hashlib.sha256(
            json.dumps(["benchmark-v1", "semantic-probes", signature]).encode()
        ).digest()[:8],
        "big",
    )
    with isolated_random(seed):
        probes, seen = [], set()
        # A single upstream range can have fewer than 256 possible inputs.
        # Resample its range per probe instead of entering its uniqueness loop.
        for _ in range(10000):
            values = old_sample_random.random_inputs(
                1, len(signature), [int if t == "int" else list for t in signature]
            )[0]
            values = tuple(value_from_json(v) for v in values)
            if values not in seen:
                seen.add(values)
                probes.append(values)
            if len(probes) == PROBE_COUNT:
                return tuple(probes)
    raise RuntimeError("Could not construct 256 distinct typed semantic probes.")


@lru_cache(maxsize=65536)
def semantic_fingerprint(canonical_source, signature):
    results = [execute(canonical_source, inputs) for inputs in typed_probes(tuple(signature))]
    # None is an invalid-execution marker and remains part of the signature.
    digest = hashlib.sha256(
        json.dumps([signature, results], separators=(",", ":")).encode()
    ).hexdigest()
    valid = sum(value is not None for value in results)
    return digest, valid
