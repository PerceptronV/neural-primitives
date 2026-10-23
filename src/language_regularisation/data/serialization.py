"""Strict common typed representation. Padding is never a semantic value."""

from __future__ import annotations

from dataclasses import dataclass

from .base import Episode, Inputs, Value, value_from_json


@dataclass(frozen=True)
class TypedSerializer:
    max_length: int = 64
    minimum: int = -50
    maximum: int = 99
    PAD = 0
    EOS = 1
    INT = 2
    LIST = 3
    END_LIST = 4
    ARG = 5
    OFFSET = 6

    @property
    def vocab_size(self):
        return self.OFFSET + self.maximum - self.minimum + 1

    def _integer(self, value):
        if type(value) is not int or not self.minimum <= value <= self.maximum:
            raise ValueError(f"Integer {value!r} outside categorical vocabulary.")
        return self.OFFSET + value - self.minimum

    def _value(self, value):
        value = value_from_json(value)
        if type(value) is int:
            return [self.INT, self._integer(value)]
        return [self.LIST] + [self._integer(v) for v in value] + [self.END_LIST]

    def _pad(self, tokens):
        tokens = tokens + [self.EOS]
        if len(tokens) > self.max_length:
            raise ValueError(
                f"Observation length {len(tokens)} exceeds maximum length {self.max_length}."
            )
        return tuple(tokens + [self.PAD] * (self.max_length - len(tokens)))

    def encode_inputs(self, inputs: Inputs):
        if not inputs:
            raise ValueError("No input arguments.")
        tokens = []
        for i, value in enumerate(inputs):
            if i:
                tokens.append(self.ARG)
            tokens.extend(self._value(value))
        return self._pad(tokens)

    def encode_output(self, output: Value):
        return self._pad(self._value(output))

    def _unpad(self, tokens):
        tokens = list(tokens)
        if len(tokens) != self.max_length or any(
            type(x) is not int or x < 0 or x >= self.vocab_size for x in tokens
        ):
            raise ValueError("Invalid observation token sequence.")
        if self.EOS not in tokens:
            raise ValueError("Missing end marker.")
        end = tokens.index(self.EOS)
        if any(x != self.PAD for x in tokens[end + 1 :]):
            raise ValueError("Non-padding tokens after end marker.")
        return tokens[:end]

    def _parse_value(self, tokens, position):
        if position >= len(tokens):
            raise ValueError("Missing typed value.")
        kind = tokens[position]
        position += 1
        if kind == self.INT:
            if position >= len(tokens) or tokens[position] < self.OFFSET:
                raise ValueError("Missing scalar integer.")
            return tokens[position] - self.OFFSET + self.minimum, position + 1
        if kind == self.LIST:
            values = []
            while position < len(tokens) and tokens[position] != self.END_LIST:
                if tokens[position] < self.OFFSET:
                    raise ValueError("Invalid list member.")
                values.append(tokens[position] - self.OFFSET + self.minimum)
                position += 1
            if position == len(tokens):
                raise ValueError("Unterminated list.")
            return tuple(values), position + 1
        raise ValueError("Missing type marker.")

    def decode_inputs(self, tokens):
        tokens = self._unpad(tokens)
        value, position = self._parse_value(tokens, 0)
        values = [value]
        while position < len(tokens):
            if tokens[position] != self.ARG:
                raise ValueError("Missing argument separator.")
            value, position = self._parse_value(tokens, position + 1)
            values.append(value)
        return tuple(values)

    def decode_output(self, tokens):
        values = self.decode_inputs(tokens)
        if len(values) != 1:
            raise ValueError("Output must contain exactly one value.")
        return values[0]


def collate_episodes(episodes: list[Episode], support_count=1, serializer=None):
    """Flatten queries while retaining the same output-independent support order."""
    import torch

    serializer = serializer or TypedSerializer()
    if support_count < 1:
        raise ValueError("Positive support count required.")
    rows = {k: [] for k in ("support_x", "support_y", "query_x", "query_y")}
    for episode in episodes:
        if len(episode.support) < support_count:
            raise ValueError("Requested more supports than available.")
        support = episode.support[:support_count]
        sx = [serializer.encode_inputs(p.x) for p in support]
        sy = [serializer.encode_output(p.y) for p in support]
        for pair in episode.query:
            rows["support_x"].append(sx)
            rows["support_y"].append(sy)
            rows["query_x"].append(serializer.encode_inputs(pair.x))
            rows["query_y"].append(serializer.encode_output(pair.y))
    if not rows["query_x"]:
        raise ValueError("Cannot collate an empty batch.")
    return {k: torch.tensor(v, dtype=torch.long) for k, v in rows.items()}
