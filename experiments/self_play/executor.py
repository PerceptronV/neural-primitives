"""Replaceable program-to-byte execution; no model or optimiser dependencies."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Execution:
    output: np.ndarray  # fixed-length uint8, including the zero-filled tail
    niche: tuple[int, ...]  # executor-defined descriptors for diverse mutation parents
    emitted: int
    steps: int


class Executor(Protocol):
    """Programs exclude the prefix; outputs exclude the learner's byte 'O' prefix.

    A neural interpreter can implement this interface without changing training.
    Its parameters are not optimised by this self-play objective: execution is a
    sampled-data boundary. Learning the interpreter needs a separate objective.
    """

    vocab_size: int
    alphabet: tuple[int, ...]
    start_token: int
    end_token: int

    def execute(
        self, program: Sequence[int], rng: np.random.Generator, output_length: int
    ) -> Execution: ...


MACROS = {
    "Z": "[-]",
    "R": "[->+<]",
    "L": "[->+++<]",
    "N": "[-<->]",
    "C": "[->+>+<<]",
    "G": "[>]",
    "H": "[<]",
    "W": "[[-]>+<]",
    "V": "[.>]",
    "X": "[-]" + "+" * 16,
}


@dataclass(frozen=True)
class Brainfuck:
    """Appendix E semantics; macros cost their executed primitive instructions.

    Resource defaults are small development choices, not paper training limits.
    Random reads are IID bytes, with our explicitly seeded NumPy RNG.
    """

    max_steps: int = 16384
    tape_length: int = 1024
    vocab_size = 256
    alphabet = tuple(map(ord, "<>+-[],.FZRLNCGHWVX"))
    start_token = ord("S")
    end_token = ord("F")

    def __post_init__(self):
        if self.max_steps < 1 or self.tape_length < 1:
            raise ValueError("Execution limits must be positive")

    def execute(self, program, rng, output_length):
        if output_length < 1 or any(token not in self.alphabet for token in program):
            raise ValueError("Expected a positive output length and valid program tokens")
        body = "".join(map(chr, program)).split("F", 1)[0]
        code = "".join(MACROS.get(c, c) for c in body)
        jumps, stack = {}, []
        for i, c in enumerate(code):
            if c == "[":
                stack.append(i)
            elif c == "]" and stack:
                opening = stack.pop()
                jumps[opening], jumps[i] = i, opening
        tape = [0] * self.tape_length
        output = np.zeros(output_length, dtype=np.uint8)
        pc = head = emitted = steps = depth = 0
        active = set()
        while pc < len(code) and steps < self.max_steps and emitted < output_length:
            c = code[pc]
            if c == ">":
                head = (head + 1) % self.tape_length
            elif c == "<":
                head = (head - 1) % self.tape_length
            elif c == "+":
                tape[head] = (tape[head] + 1) % 256
            elif c == "-":
                tape[head] = (tape[head] - 1) % 256
            elif c == ",":
                tape[head] = int(rng.integers(256))
            elif c == ".":
                output[emitted] = tape[head]
                emitted += 1
            elif c == "[" and pc in jumps:
                if tape[head] == 0:
                    pc = jumps[pc]
                else:
                    active.add(pc)
                    depth = max(depth, len(active))
            elif c == "]" and pc in jumps:
                opening = jumps[pc]
                if tape[head] != 0:
                    pc = opening
                else:
                    active.discard(opening)
            pc += 1
            steps += 1
        niche = (min(depth, 8), sum(len(body) > edge for edge in (8, 16, 32)))
        return Execution(output, niche, emitted, steps)
