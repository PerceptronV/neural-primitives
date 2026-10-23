"""Stable namespaces independent of Python hash randomisation and process order."""

import hashlib
import json
import random
from contextlib import contextmanager
from threading import RLock

from .base import BASE_SEEDS

VERSION = "benchmark-v1"
_RANDOM_LOCK = RLock()


def seed_for(domain, experiment, partition, shard=0, record=0, purpose="episode"):
    if partition not in BASE_SEEDS:
        raise ValueError(f"Unknown partition {partition!r}")
    payload = (
        VERSION,
        domain,
        experiment,
        partition,
        shard,
        record,
        purpose,
        BASE_SEEDS[partition],
    )
    return int.from_bytes(hashlib.sha256(json.dumps(payload).encode()).digest()[:8], "big")


@contextmanager
def isolated_random(seed):
    """Upstream uses global random; isolate and restore it under a process-local lock."""
    with _RANDOM_LOCK:
        previous = random.getstate()
        random.seed(seed)
        try:
            yield
        finally:
            random.setstate(previous)
