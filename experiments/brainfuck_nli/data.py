"""Index-seeded episodes. Program text and execution metadata stay evaluator-side."""

import hashlib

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


def batch(recipe, partition, index, device):
    partition_id = {"train": 0, "validation": 1}[partition]
    rng = np.random.default_rng(np.random.SeedSequence([recipe["data_seed"], partition_id, index]))
    machine = Brainfuck(recipe["reference_steps"], recipe["tape_length"])
    shape = (recipe["batch"], 4, max(recipe["input_length"], recipe["output_limit"]))
    xs = np.zeros(shape, dtype=np.int64)
    ys = np.zeros_like(xs)
    ledger = []
    for row in range(recipe["batch"]):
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
