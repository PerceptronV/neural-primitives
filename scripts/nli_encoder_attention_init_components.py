"""Separate the two local attention initialisation changes at fixed random draws."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from nli_cumulative_smoke import CumulativeModel, ENDPOINT, HORIZON, PILOT, train, write


@torch.no_grad()
def component_model(condition):
    if condition not in ("scale", "bias"):
        raise ValueError(condition)
    model = CumulativeModel(2)
    for layer in model.producer.pair_encoder.encoder.layers:
        a = layer.attention
        for p in (a.query, a.key, a.value):
            if condition == "scale":
                p.weight.mul_(math.sqrt(1.5))
            else:
                p.bias.zero_()
        if condition == "bias":
            a.output.bias.zero_()
    return model


def verify(seed, condition):
    torch.manual_seed(47200 + seed)
    original = CumulativeModel(2).state_dict()
    rng = torch.get_rng_state()
    torch.manual_seed(47200 + seed)
    changed = component_model(condition).state_dict()
    assert torch.equal(torch.get_rng_state(), rng)
    assert original.keys() == changed.keys()
    prefix = "producer.pair_encoder.encoder.layers.0.attention."
    if condition == "scale":
        expected = {prefix + kind + ".weight" for kind in ("query", "key", "value")}
    else:
        expected = {prefix + kind + ".bias" for kind in ("query", "key", "value", "output")}
    actual = {name for name in original if not torch.equal(original[name], changed[name])}
    assert actual == expected
    for name in actual:
        if condition == "scale":
            assert torch.equal(changed[name], original[name] * math.sqrt(1.5))
        else:
            assert torch.count_nonzero(changed[name]).item() == 0
    return sorted(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition", choices=("scale", "bias"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    seeds = list(range(3))
    delta = [verify(seed, args.condition) for seed in seeds]
    write(out / "protocol.json", dict(condition=args.condition, endpoint=ENDPOINT, horizon=HORIZON,
          seeds=seeds, changed_tensors_by_seed=delta, gpu=torch.cuda.get_device_name(0),
          cpu_initialisation_rng_equal=True,
          sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  (Path(__file__), Path(__file__).with_name("nli_cumulative_smoke.py"), PILOT / "data.npz")}))
    with np.load(PILOT / "data.npz") as bank:
        target = bank["d1_y"][:, -1]
    counts = []
    for seed in seeds:
        train(args.condition, seed, out, model_factory=component_model)
        ledger = json.loads((out / f"seed-{seed}.json").read_text())
        pred = np.asarray(ledger["predictions"])
        assert pred.shape == target.shape
        count = int((pred == target).all(axis=-1).sum())
        assert count == ledger["history"][-1]["exact"]
        counts.append(count)
    write(out / "results.json", dict(counts=counts, total=sum(counts), n=len(seeds)*len(target)))


if __name__ == "__main__":
    main()
