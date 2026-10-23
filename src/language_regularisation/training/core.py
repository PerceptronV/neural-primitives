"""Domain adapters expose only declared evidence to producers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

from language_regularisation.common.interfaces import Program


@dataclass(frozen=True)
class TrainConfig:
    updates: int = 128
    batch_size: int = 32
    learning_rate: float = 2e-4
    checkpoints: tuple[int, ...] = (8, 32, 128)
    gradient_clip: float = 2.0
    optimiser: str = "adam"
    query_batch_size: int = 64
    device: str = "cpu"
    checkpoint_activations: bool = True

    def __post_init__(self):
        if (
            self.updates < 1
            or self.batch_size < 1
            or self.learning_rate <= 0
            or self.query_batch_size < 1
            or self.gradient_clip < 0
        ):
            raise ValueError("Invalid acquisition budget")
        if not self.checkpoints or tuple(sorted(set(self.checkpoints))) != tuple(self.checkpoints):
            raise ValueError("Checkpoints must be sorted and unique")
        if min(self.checkpoints) < 0 or max(self.checkpoints) > self.updates:
            raise ValueError("Checkpoint outside learning budget")
        if self.optimiser not in {"adam", "sgd"}:
            raise ValueError("Supported optimisers are adam and sgd")


class Records(Protocol):
    """Lazy or materialised execution records; metadata never becomes model input."""

    record_ids: tuple[str, ...]
    example_ids: tuple[str, ...]
    task_ids: tuple[str, ...]
    partition: str

    def __len__(self) -> int: ...
    def batch(self, indices, device="cpu") -> dict[str, Tensor]: ...
    def subset(self, indices) -> Records: ...
    def assert_inner(self) -> None: ...


def _indices(indices, size):
    if isinstance(indices, slice):
        return torch.tensor(list(range(*indices.indices(size))), dtype=torch.long)
    result = torch.as_tensor(indices, dtype=torch.long).cpu().reshape(-1)
    if (result < 0).any() or (result >= size).any():
        raise IndexError("Record index outside dataset")
    return result


@dataclass
class IndexedRecords:
    source: Records
    indices: tuple[int, ...]

    def __post_init__(self):
        if not self.indices or len(set(self.indices)) != len(self.indices):
            raise ValueError("Subset must contain distinct execution records")
        if min(self.indices) < 0 or max(self.indices) >= len(self.source):
            raise IndexError("Record subset outside dataset")
        self.record_ids = tuple(self.source.record_ids[i] for i in self.indices)
        self.task_ids = tuple(self.source.task_ids[i] for i in self.indices)
        self.example_ids = tuple(
            getattr(self.source, "example_ids", self.source.record_ids)[i] for i in self.indices
        )
        self.partition = self.source.partition

    def __len__(self):
        return len(self.indices)

    def batch(self, indices, device="cpu"):
        return self.source.batch([self.indices[i] for i in _indices(indices, len(self))], device)

    def subset(self, indices):
        return IndexedRecords(
            self.source, tuple(self.indices[i] for i in _indices(indices, len(self)))
        )

    def assert_inner(self):
        if self.partition != "train_fit":
            raise ValueError("inner updates require train_fit")
        if len(set(self.task_ids)) < 2:
            raise ValueError("Acquisition must span multiple task meanings")


@dataclass
class ConcatenatedRecords:
    parts: tuple[Records, ...]
    partition: str = "train_fit"

    def __post_init__(self):
        if not self.parts or any(len(part) < 1 for part in self.parts):
            raise ValueError("Cannot concatenate empty datasets")
        self.record_ids = tuple(identifier for part in self.parts for identifier in part.record_ids)
        self.task_ids = tuple(identifier for part in self.parts for identifier in part.task_ids)
        self.example_ids = tuple(
            identifier
            for part in self.parts
            for identifier in getattr(part, "example_ids", part.record_ids)
        )
        if len(set(self.record_ids)) != len(self.record_ids):
            raise ValueError("Duplicate execution records across training allocations")

    def __len__(self):
        return len(self.record_ids)

    def batch(self, indices, device="cpu"):
        selected = _indices(indices, len(self))
        if not len(selected):
            raise ValueError("Empty record batch")
        pieces, positions, offset = [], [], 0
        for part in self.parts:
            mask = (selected >= offset) & (selected < offset + len(part))
            if mask.any():
                pieces.append(part.batch(selected[mask] - offset, device))
                positions.append(torch.nonzero(mask, as_tuple=False).flatten())
            offset += len(part)
        keys = pieces[0].keys()
        if any(piece.keys() != keys for piece in pieces):
            raise ValueError("Incompatible record batch fields")
        restore = torch.cat(positions).argsort().to(device)
        return {
            key: torch.cat([piece[key] for piece in pieces]).index_select(0, restore)
            for key in keys
        }

    def subset(self, indices):
        return IndexedRecords(self, tuple(map(int, _indices(indices, len(self)))))

    def assert_inner(self):
        if self.partition != "train_fit":
            raise ValueError("inner updates require train_fit")
        if len(set(self.task_ids)) < 2:
            raise ValueError("Acquisition must span multiple task meanings")


def concatenate_records(*parts, partition="train_fit"):
    return ConcatenatedRecords(tuple(parts), partition)


@dataclass
class TensorRecords:
    tensors: dict[str, Tensor]
    record_ids: tuple[str, ...]
    task_ids: tuple[str, ...]
    partition: str
    example_ids: tuple[str, ...] | None = None

    def __post_init__(self):
        if not self.tensors or not self.record_ids:
            raise ValueError("Empty corpus")
        n = len(self.record_ids)
        if self.example_ids is None:
            self.example_ids = self.record_ids
        if len(self.example_ids) != n:
            raise ValueError("Mismatched labelled example count")
        if len(self.task_ids) != n or any(len(v) != n for v in self.tensors.values()):
            raise ValueError("Mismatched record count")
        if len(set(self.record_ids)) != n:
            raise ValueError("Duplicate execution records")

    def __len__(self):
        return len(self.record_ids)

    def batch(self, indices, device="cpu"):
        return {k: v[indices].to(device) for k, v in self.tensors.items()}

    def subset(self, indices):
        ids = list(map(int, indices))
        return TensorRecords(
            {k: v[ids] for k, v in self.tensors.items()},
            tuple(self.record_ids[i] for i in ids),
            tuple(self.task_ids[i] for i in ids),
            self.partition,
            tuple(self.example_ids[i] for i in ids),
        )

    def assert_inner(self):
        if self.partition != "train_fit":
            raise ValueError("inner updates require train_fit")
        if len(set(self.task_ids)) < 2:
            raise ValueError("Acquisition must span multiple task meanings")


class TaskAdapter(ABC):
    def auxiliary_loss(self, producer, program):
        """Explicit producer regularisation; primary task objectives return zero."""
        return program.values.new_zeros(())

    @abstractmethod
    def produce(self, producer, batch) -> Program: ...
    @abstractmethod
    def predict(self, consumer: Callable, batch, program): ...
    @abstractmethod
    def loss(self, prediction, batch) -> Tensor: ...
    @abstractmethod
    def metrics(self, prediction, batch) -> dict[str, float]: ...


def stop_at_eos(tokens, *, eos_id=1, pad_id=0):
    """Decode a parallel prediction with explicit end-of-sequence semantics."""
    if tokens.ndim != 2:
        raise ValueError("Predicted token sequences must be B,T")
    previous_ends = tokens.eq(eos_id).long().cumsum(-1) - tokens.eq(eos_id).long()
    return tokens.masked_fill(previous_ends > 0, pad_id)


def symbolic_exact_matches(prediction, target, *, pad_id=0, strict=True):
    """Type/length/value exactness after predicted EOS, rejecting malformed outputs.

    Loss masks target padding. At inference, the first predicted EOS stops output,
    so untrained parallel tail logits are discarded before strict parsing.
    """
    tokens = prediction.argmax(-1) if prediction.ndim == 3 else prediction
    if tokens.shape != target.shape:
        raise ValueError("Prediction and target sequence shapes differ")
    if not strict:
        return (tokens.eq(target) | target.eq(pad_id)).all(-1)
    from language_regularisation.data.serialization import TypedSerializer

    serializer = TypedSerializer(max_length=target.shape[-1])
    if pad_id != serializer.PAD:
        raise ValueError("Strict typed evaluation requires the serializer padding identifier")
    decoded = stop_at_eos(tokens, eos_id=serializer.EOS, pad_id=pad_id)
    outcomes = []
    for candidate, expected in zip(decoded.detach().cpu().tolist(), target.detach().cpu().tolist()):
        expected_value = serializer.decode_output(expected)  # corrupt targets are a data error
        try:
            actual = serializer.decode_output(candidate)
            outcomes.append(type(actual) is type(expected_value) and actual == expected_value)
        except ValueError:
            outcomes.append(False)
    return torch.tensor(outcomes, device=target.device, dtype=torch.bool)


class SymbolicAdapter(TaskAdapter):
    def __init__(self, pad_id=0, *, strict=True, objective="task_only"):
        self.pad_id, self.strict = pad_id, strict
        if objective not in {"task_only", "grouped_with_grounding"}:
            raise ValueError("Unknown grouped symbolic objective")
        self.objective = objective

    def auxiliary_loss(self, producer, program):
        if self.objective == "task_only":
            return super().auxiliary_loss(producer, program)
        if not hasattr(producer, "auxiliary_loss"):
            raise ValueError("Grouped state grounding requires a NEO producer")
        return producer.auxiliary_loss(program, objective=self.objective)

    def produce(self, producer, batch):
        program = producer(batch["support_x"], batch["support_y"])
        expected = getattr(getattr(producer, "config", None), "channel", None)
        if expected is not None and program.channel != expected:
            raise ValueError("Producer output channel differs from the registered condition")
        return program.validate(hard=True)

    def predict(self, consumer, batch, program):
        return consumer(batch["query_x"], program)

    def loss(self, prediction, batch):
        y = batch["query_y"]
        return F.cross_entropy(prediction.flatten(0, 1), y.flatten(), ignore_index=self.pad_id)

    def exact_matches(self, prediction, batch):
        return symbolic_exact_matches(
            prediction, batch["query_y"], pad_id=self.pad_id, strict=self.strict
        )

    def metrics(self, prediction, batch):
        return {
            "exact_accuracy": float(self.exact_matches(prediction, batch).float().mean()),
            "loss": float(self.loss(prediction, batch)),
        }


class ManipulationAdapter(TaskAdapter):
    def __init__(self, *, privileged_oracle=False, cvae=False, kl_weight=10.0):
        self.privileged_oracle = privileged_oracle
        self.cvae = cvae
        if kl_weight < 0:
            raise ValueError("KL weight must be nonnegative")
        self.kl_weight = kl_weight

    def produce(self, producer, batch):
        # Category factors enter only the explicitly privileged oracle condition.
        key = "oracle_factors" if self.privileged_oracle else "exemplar"
        if key not in batch:
            raise ValueError(f"Missing {key} for the registered manipulation condition")
        program = producer(batch[key])
        expected = getattr(producer, "channel", None)
        if expected is not None and program.channel != expected:
            raise ValueError("Producer output channel differs from the registered condition")
        return program.validate(hard=True)

    def predict(self, consumer, batch, program):
        inputs = (batch["scene"], batch["state"], program)
        if self.cvae:
            return consumer(*inputs, batch["actions"], batch["valid_mask"])
        return consumer(*inputs)

    def loss(self, prediction, batch):
        if isinstance(prediction, tuple):
            if not self.cvae:
                raise ValueError("Posterior supplied to a deterministic adapter")
            actions, mu, logvar = prediction
            kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
            return self.loss(actions, batch) + self.kl_weight * kl
        mask = batch["valid_mask"].to(prediction.dtype)
        if mask.ndim != 2 or not (mask.sum(-1) > 0).all():
            raise ValueError("Every chunk requires at least one valid action")
        error = (prediction - batch["actions"]).abs() * mask[..., None]
        return (error.sum((-1, -2)) / (prediction.shape[-1] * mask.sum(-1))).mean()

    def metrics(self, prediction, batch):
        return {"action_l1": float(self.loss(prediction, batch))}


class BatchSchedule:
    """Identical seeded data order across methods; repeats never count as new examples."""

    def __init__(self, size, batch_size, seed):
        self.size = size
        self.batch_size = batch_size
        self.rng = torch.Generator().manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long)
        self.offset = 0

    def next(self):
        pieces = []
        remaining = self.batch_size
        while remaining:
            if self.offset == len(self.order):
                self.order = torch.randperm(self.size, generator=self.rng)
                self.offset = 0
            count = min(remaining, len(self.order) - self.offset)
            pieces.append(self.order[self.offset : self.offset + count])
            self.offset += count
            remaining -= count
        return torch.cat(pieces)
