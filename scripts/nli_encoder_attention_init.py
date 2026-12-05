"""Matched 6k smoke changing only the local G attention initialisation."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from nli_cumulative_smoke import CumulativeModel, ENDPOINT, HORIZON, PILOT, train, write


@torch.no_grad()
def attention_init(stage):
    model = CumulativeModel(2)
    for layer in model.producer.pair_encoder.encoder.layers:
        attention = layer.attention
        for projection in (attention.query, attention.key, attention.value):
            projection.weight.mul_(math.sqrt(1.5))
            projection.bias.zero_()
        attention.output.bias.zero_()
    return model


def verify(seed):
    torch.manual_seed(47200 + seed)
    original = CumulativeModel(2).state_dict()
    rng = torch.get_rng_state()
    torch.manual_seed(47200 + seed)
    changed = attention_init(2).state_dict()
    assert torch.equal(torch.get_rng_state(), rng)
    assert original.keys() == changed.keys()
    prefix = "producer.pair_encoder.encoder.layers.0.attention."
    scales = {prefix + kind + ".weight" for kind in ("query", "key", "value")}
    zeros = {prefix + kind + ".bias" for kind in ("query", "key", "value", "output")}
    actual = {name for name in original if not torch.equal(original[name], changed[name])}
    assert actual == scales | zeros
    for name in scales:
        assert torch.equal(changed[name], original[name] * math.sqrt(1.5))
    for name in zeros:
        assert torch.count_nonzero(changed[name]).item() == 0
    return sorted(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    seeds = list(range(3))
    delta = [verify(seed) for seed in seeds]
    write(out / "protocol.json", dict(endpoint=ENDPOINT, horizon=HORIZON, seeds=seeds,
          changed_tensors_by_seed=delta, gpu=torch.cuda.get_device_name(0),
          cpu_initialisation_rng_equal=True,
          sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  (Path(__file__), Path(__file__).with_name("nli_cumulative_smoke.py"), PILOT / "data.npz")}))
    with np.load(PILOT / "data.npz") as bank:
        target = bank["d1_y"][:, -1]
    counts = []
    for seed in seeds:
        train("attention-initialisation", seed, out, model_factory=attention_init)
        ledger = json.loads((out / f"seed-{seed}.json").read_text())
        pred = np.asarray(ledger["predictions"])
        assert pred.shape == target.shape
        count = int((pred == target).all(axis=-1).sum())
        assert count == ledger["history"][-1]["exact"]
        counts.append(count)
    write(out / "results.json", dict(counts=counts, total=sum(counts), n=3 * len(target)))


if __name__ == "__main__":
    main()
