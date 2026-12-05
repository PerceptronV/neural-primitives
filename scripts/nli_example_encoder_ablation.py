"""Paired factorial experiment on the generator's example encoder."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

from nli_cumulative_smoke import CumulativeModel, ENDPOINT, HORIZON, PILOT, train, write
from language_regularisation.models.symbolic.shared.attention import Positions


# The three digits select global positions, pre-layer normalisation and ReLU.
CELLS = ("000", "100", "010", "001", "110", "101", "011", "111")
def factorial_model(cell):
    if cell not in CELLS:
        raise ValueError(f"Unknown encoder condition: {cell}")
    return ExampleEncoder(cell)


class ExampleEncoder(CumulativeModel):
    def __init__(self, cell):
        super().__init__(2)
        self.global_positions, pre_norm, relu = (flag == "1" for flag in cell)
        enc = self.producer.pair_encoder
        if self.global_positions:
            enc.types = None
        enc.positions = Positions(64, 24)
        enc.encoder = nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0.0, norm_first=pre_norm, batch_first=True,
            activation="relu" if relu else "gelu")

    def encode(self, x, y):
        batch, pairs, length = x.shape
        enc = self.producer.pair_encoder
        embed = self.producer.embedding
        slots = enc.slots.expand(batch * pairs, -1, -1)
        source, target = (embed(v.flatten(0, 1) + 1) for v in (x, y))
        if self.global_positions:
            seq = enc.positions(torch.cat((slots, source, target), dim=1))
        else:
            seq = torch.cat((slots, enc.positions(source) + enc.types[0],
                             enc.positions(target) + enc.types[1]), dim=1)
        hidden = enc.encoder(seq)[:, :slots.shape[1]]
        return hidden.reshape(batch, pairs, slots.shape[1], -1).mean(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", choices=(0, 1), type=int)
    args = parser.parse_args()
    if args.worker is not None:
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        torch.backends.mha.set_fastpath_enabled(False)
        # Distribute individual seed runs evenly; both workers prioritise single edits.
        jobs = list(itertools.product(CELLS, range(3)))
        for cell, seed in jobs[args.worker::2]:
            train(cell, seed, args.out/cell, model_factory=factorial_model)
        return
    import subprocess
    args.out.mkdir(parents=True, exist_ok=False)
    for cell in CELLS:
        (args.out / cell).mkdir()
    dataset_hash = hashlib.sha256((PILOT/"data.npz").read_bytes()).hexdigest()
    assert dataset_hash == json.loads((PILOT/"training/lab/settings.json").read_text())["data_sha256"]
    write(args.out/"protocol.json", dict(cells=CELLS, seeds=[0,1,2],
          factors=["continuous positions without type embeddings", "pre-LayerNorm", "ReLU"],
          anchor="cumulative stage 2; all eight use identical PyTorch encoder-layer initial weights per seed",
          accuracy="direct relaxed whole-list matches on 192 common familiar tasks",
          endpoint=ENDPOINT, clock=HORIZON, data_sha256=dataset_hash,
          sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   [Path(__file__),Path(__file__).with_name("nli_cumulative_smoke.py")]}))
    jobs = []
    for gpu in (0, 1):
        with (args.out/f"gpu-{gpu}.log").open("x") as stream:
            jobs.append(subprocess.Popen([sys.executable, "-u", __file__, str(args.out), "--worker", str(gpu)],
                stdout=stream, stderr=stream, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))))
    codes = [p.wait() for p in jobs]
    if any(codes):
        raise RuntimeError(f"Worker exits: {codes}")


if __name__ == "__main__":
    main()
