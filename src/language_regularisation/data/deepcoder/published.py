"""Immutable ExeDec test records, with fresh independent evaluation folds."""

import hashlib
import json
import random
from pathlib import Path

from ..base import Episode, EvaluatorRecord, Pair, value_from_json
from ..randomness import seed_for
from .semantics import canonicalise, dsl, execute, input_signature

PUBLISHED_SHA256 = {
    "ADD_OP_FUNCTIONALITY": "814a7c6114c6efb276a92eef63c4feeda412c52acd65caa41825c09ca456710a",
    "COMPOSE_DIFFERENT_CONCEPTS": "0acdb1d9a502278ea6f3d2ec92db1b903e849464af4b9a078cdbc801f1457cb5",
    "COMPOSE_NEW_OP": "cb3159d22cf3e8e7567cc5c1339e5a94f5bb75177de23cee8323480aa45a7d02",
    "LENGTH_GENERALIZATION": "5230506b594069f48d52658fb78647e0d79e1178d3c01ab7aefdd135791f0c77",
    "NONE": "285a425c3a63bde4c860631a3cebff642ff57e06c012a29b08daaa676441366a",
    "SWITCH_CONCEPT_ORDER": "6050bc79613d6fd33ed0fc783a25ea60189a5ce6e40fc842bc20bfd3291ed537",
}


def published_pairs(record):
    pairs = []
    for x, y in zip(record["inputs"], record["outputs"], strict=True):
        inputs = tuple(value_from_json(v) for v in dsl.ProgramState.from_str(x).state)
        output = value_from_json(dsl.str_to_result(y))
        pairs.append(Pair(inputs, output))
    return tuple(pairs)


def verify_published(path, experiment, check_execution=True):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PUBLISHED_SHA256[experiment]:
        raise ValueError("Published test checksum mismatch; keep released records unchanged.")
    count = 0
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            pairs = published_pairs(record)
            if len(pairs) != 3 or len({p.x for p in pairs}) != 3:
                raise ValueError("Released record does not have three distinct input pairs.")
            if check_execution:
                for pair in pairs:
                    if execute(record["program"], pair.x) != pair.y:
                        raise ValueError(
                            f"Released output disagrees with pinned interpreter at {record['index']}."
                        )
            count += 1
    if count != 1000:
        raise ValueError("Released file must contain exactly 1000 records.")
    return {"path": str(path), "sha256": digest, "records": count, "pairs_per_record": 3}


def published_folds(path, experiment, support_count=2):
    """Each yielded fold is independent; runners must reset search state and freeze weights."""
    if support_count not in (1, 2):
        raise ValueError("Published folds support one or two examples only.")
    verify_published(path, experiment)
    with Path(path).open() as handle:
        for line in handle:
            record = json.loads(line)
            pairs = published_pairs(record)
            canonical = canonicalise(record["program"])
            for held_out in range(3):
                others = [i for i in range(3) if i != held_out]
                random.Random(
                    seed_for(
                        "deepcoder",
                        experiment,
                        "test_published",
                        held_out,
                        record["index"],
                        "support_order",
                    )
                ).shuffle(others)
                identifier = f"deepcoder/{experiment}/published/{record['index']}/fold{held_out}/s{support_count}"
                yield (
                    Episode(
                        identifier,
                        "test_published",
                        tuple(pairs[i] for i in others[:support_count]),
                        (pairs[held_out],),
                    ),
                    EvaluatorRecord(
                        identifier,
                        canonical,
                        {
                            "fold": held_out,
                            "published_index": record["index"],
                            "input_signature": input_signature(pairs[0].x),
                            "reset_search_required": True,
                            "frozen_weights_required": True,
                        },
                    ),
                )
