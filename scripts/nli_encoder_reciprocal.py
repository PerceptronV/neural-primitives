"""Train the stage-2 backend with the factorial encoder's unmodified starting weights."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from nli_cumulative_smoke import CumulativeModel, ENDPOINT, PILOT, train, write
from nli_example_encoder_ablation import ExampleEncoder


@torch.no_grad()
def reciprocal_model(stage):
    with torch.random.fork_rng(devices=[]):
        packed = ExampleEncoder("000")
    local = CumulativeModel(2)
    source = packed.producer.pair_encoder.encoder
    target = local.producer.pair_encoder.encoder.layers[0]
    qkv = [target.attention.query, target.attention.key, target.attention.value]
    for projection, weight, bias in zip(qkv, source.self_attn.in_proj_weight.chunk(3),
                                        source.self_attn.in_proj_bias.chunk(3), strict=True):
        projection.weight.copy_(weight)
        projection.bias.copy_(bias)
    for destination, initial in [(target.attention.output, source.self_attn.out_proj),
                                 (target.feedforward[0], source.linear1),
                                 (target.feedforward[2], source.linear2),
                                 (target.norm1, source.norm1), (target.norm2, source.norm2)]:
        destination.load_state_dict(initial.state_dict())
    return local


def initial_parity(seed):
    with np.load(PILOT / "data.npz") as bank:
        x, y = [torch.tensor(bank[f"d1_{k}"][:, :-1], dtype=torch.long) for k in ("x", "y")]
    torch.manual_seed(47200 + seed)
    packed = ExampleEncoder("000").eval().double()
    torch.manual_seed(47200 + seed)
    local = reciprocal_model("packed-init").eval().double()
    original = {n: p for n, p in packed.named_parameters() if ".pair_encoder.encoder." not in n}
    copied = {n: p for n, p in local.named_parameters() if ".pair_encoder.encoder." not in n}
    assert original.keys() == copied.keys()
    assert all(torch.equal(original[n], copied[n]) for n in original)
    with torch.no_grad():
        a, b = (m.encode(x, y) for m in (packed, local))
        logits_a, logits_b = packed.logits(a), local.logits(b)
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(logits_a, logits_b, rtol=1e-12, atol=1e-12)
    return dict(seed=seed, max_embedding_error=(a-b).abs().max().item(),
                max_logit_error=(logits_a-logits_b).abs().max().item(), n=len(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    write(out / "protocol.json", dict(
        initial_parity_float64=[initial_parity(seed) for seed in range(3)], endpoint=ENDPOINT,
        data_sha256=hashlib.sha256((PILOT / "data.npz").read_bytes()).hexdigest(),
        sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 [Path(__file__), Path(__file__).with_name("nli_cumulative_smoke.py"),
                  Path(__file__).with_name("nli_example_encoder_ablation.py")]}))
    torch.set_float32_matmul_precision("high")
    for seed in range(3):
        train("packed-init", seed, out, model_factory=reciprocal_model)


if __name__ == "__main__":
    main()
