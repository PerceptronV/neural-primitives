"""Index-seeded episodes. Program text and execution metadata stay evaluator-side."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from experiments.self_play.executor import Brainfuck


class InputBytes:
    """Reference ',' reads the supplied query bytes, then zero at EOF."""

    def __init__(self, values):
        self.values = iter(values)

    def integers(self, high):
        assert high == 256
        return next(self.values, 0)


@lru_cache(maxsize=4)
def program_bank(path, digest):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Brainfuck program bank checksum mismatch")
    rows = json.loads(payload)
    if len({r["source"] for r in rows}) != len(rows) or len(
        {r["fingerprint"] for r in rows}
    ) != len(rows):
        raise ValueError("Duplicate source or behavioural fingerprint")
    bank = {
        part: [r["source"].encode("ascii") for r in rows if r["partition"] == part]
        for part in ("train", "validation")
    }
    if not all(bank.values()) or sum(map(len, bank.values())) != len(rows):
        raise ValueError("Invalid program bank partitions")
    return bank


def batch(recipe, partition, index, device):
    partition_id = {"train": 0, "validation": 1}[partition]
    rng = np.random.default_rng(np.random.SeedSequence([recipe["data_seed"], partition_id, index]))
    machine = Brainfuck(recipe["reference_steps"], recipe["tape_length"])
    shape = (recipe["batch"], 4, max(recipe["input_length"], recipe["output_limit"]))
    xs = np.zeros(shape, dtype=np.int64)
    ys = np.zeros_like(xs)
    ledger = []
    for row in range(recipe["batch"]):
        if "program_bank" in recipe:
            programs = program_bank(recipe["program_bank"], recipe["program_bank_sha256"])[
                partition
            ]
            if partition == "validation":
                program = programs[index * recipe["batch"] + row]
            else:
                program = programs[int(rng.integers(len(programs)))]
        else:
            while True:
                program = bytes(map(int, rng.choice(machine.alphabet, recipe["program_limit"])))
                program = program.split(b"F", 1)[0]
                bucket = int.from_bytes(hashlib.sha256(program).digest()[:4], "big") % 10
                if (bucket == 0) == bool(partition_id):
                    break
        inputs = rng.integers(256, size=(4, recipe["input_length"]), dtype=np.uint8)
        limits = []
        for pair, x in enumerate(inputs):
            result = machine.execute(program, InputBytes(x), recipe["output_limit"])
            xs[row, pair, : len(x)] = x.astype(np.int64) + 1
            ys[row, pair, : result.emitted] = result.output[: result.emitted].astype(np.int64) + 1
            limits.append([result.emitted, result.steps])
        ledger.append({"source": program.decode(), "execution": limits})
    return torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device), ledger
