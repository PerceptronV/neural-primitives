"""Domain-neutral observation records contain no evaluator source information."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TypeAlias

Value: TypeAlias = int | tuple[int, ...]
Inputs: TypeAlias = tuple[Value, ...]
PARTITIONS = ("train_fit", "train_outer_query", "val_id", "test_id", "test_ood", "test_published")
BASE_SEEDS = dict(zip(PARTITIONS, (4101, 4102, 4103, 4104, 4105, 4106)))


def value_from_json(value) -> Value:
    if type(value) is int:
        return value
    if isinstance(value, (tuple, list)) and all(type(x) is int for x in value):
        return tuple(value)
    raise ValueError("Observations must be integers or integer lists, not booleans.")


@dataclass(frozen=True)
class Pair:
    x: Inputs
    y: Value

    def __post_init__(self):
        if not self.x:
            raise ValueError("At least one input argument is required.")
        object.__setattr__(self, "x", tuple(value_from_json(v) for v in self.x))
        object.__setattr__(self, "y", value_from_json(self.y))

    def to_dict(self):
        return {"x": self.x, "y": self.y}


@dataclass(frozen=True)
class Episode:
    id: str
    partition: str
    support: tuple[Pair, ...]
    query: tuple[Pair, ...]

    def __post_init__(self):
        if self.partition not in PARTITIONS:
            raise ValueError(f"Unknown partition {self.partition!r}.")
        if not self.id or not self.support or not self.query:
            raise ValueError("Episode requires an identifier, support and query evidence.")
        pairs = self.support + self.query
        if len({p.x for p in pairs}) != len(pairs):
            raise ValueError("Support and query inputs must all be distinct.")

    def to_dict(self):
        return {
            "id": self.id,
            "partition": self.partition,
            "support": [p.to_dict() for p in self.support],
            "query": [p.to_dict() for p in self.query],
        }

    @classmethod
    def from_dict(cls, record):
        if set(record) != {"id", "partition", "support", "query"}:
            raise ValueError("Learner records may not contain metadata or unknown fields.")
        return cls(
            record["id"],
            record["partition"],
            tuple(Pair(**p) for p in record["support"]),
            tuple(Pair(**p) for p in record["query"]),
        )


@dataclass(frozen=True)
class EvaluatorRecord:
    """Never supplied to collation or a producer/consumer forward call."""

    id: str
    canonical_source: str
    attributes: dict

    def to_dict(self):
        return {
            "id": self.id,
            "canonical_source": self.canonical_source,
            "attributes": self.attributes,
        }


class EpisodeSource(ABC):
    domain: str
    experiment: str

    @abstractmethod
    def candidates(
        self, partition: str, shard: int = 0
    ) -> Iterator[tuple[Episode, EvaluatorRecord]]:
        """Yield deterministic candidate episodes; the manifest writer audits them."""
