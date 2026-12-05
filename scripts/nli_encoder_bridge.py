"""Train the common PyTorch pair encoder with the exact stage-2 starting weights."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from nli_cumulative_smoke import CumulativeModel, ENDPOINT, PILOT, train, write
from nli_example_encoder_ablation import ExampleEncoder


@torch.no_grad()
def bridge_model(stage):
    # Rewind only the CPU generator used for parameter initialisation.
    with torch.random.fork_rng(devices=[]):
        local = CumulativeModel(2)
    packed = ExampleEncoder("000")
    original = local.producer.pair_encoder.encoder.layers[0]
    block = packed.producer.pair_encoder.encoder
    qkv = [original.attention.query, original.attention.key, original.attention.value]
    block.self_attn.in_proj_weight.copy_(torch.cat([p.weight for p in qkv]))
    block.self_attn.in_proj_bias.copy_(torch.cat([p.bias for p in qkv]))
    for target, source in [(block.self_attn.out_proj, original.attention.output),
                           (block.linear1, original.feedforward[0]),
                           (block.linear2, original.feedforward[2]),
                           (block.norm1, original.norm1), (block.norm2, original.norm2)]:
        target.load_state_dict(source.state_dict())
    return packed


def initial_parity(seed):
    # Real pilot inputs cover all source positions and include examples of each operation.
    with np.load(PILOT / "data.npz") as bank:
        x, y = [torch.tensor(bank[f"d1_{k}"][:, :-1], dtype=torch.long) for k in ("x", "y")]
    torch.manual_seed(47200 + seed)
    direct = CumulativeModel(2).eval().double()
    torch.manual_seed(47200 + seed)
    packed = bridge_model("stage-2-init").eval().double()
    local_shared = {n: p for n, p in direct.named_parameters() if ".pair_encoder.encoder." not in n}
    packed_shared = {n: p for n, p in packed.named_parameters() if ".pair_encoder.encoder." not in n}
    assert local_shared.keys() == packed_shared.keys()
    assert all(torch.equal(local_shared[n], packed_shared[n]) for n in local_shared)
    with torch.no_grad():
        a, b = (m.encode(x, y) for m in (direct, packed))
        logit_a, logit_b = direct.logits(a), packed.logits(b)
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(logit_a, logit_b, rtol=1e-12, atol=1e-12)
    return dict(seed=seed, max_embedding_error=(a-b).abs().max().item(),
                max_logit_error=(logit_a-logit_b).abs().max().item(), n=len(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    parity = [initial_parity(seed) for seed in range(3)]
    write(out / "protocol.json", dict(
        initial_parity_float64=parity, endpoint=ENDPOINT,
        data_sha256=hashlib.sha256((PILOT / "data.npz").read_bytes()).hexdigest(),
        sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 [Path(__file__), Path(__file__).with_name("nli_cumulative_smoke.py"),
                  Path(__file__).with_name("nli_example_encoder_ablation.py")]}))
    torch.set_float32_matmul_precision("high")
    for seed in range(3):
        train("stage-2-init", seed, out, model_factory=bridge_model)


if __name__ == "__main__":
    main()
