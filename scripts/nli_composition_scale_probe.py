"""Paired D-only learning diagnostic for the composition NLI embedding scales."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.nli_paper_control.composed_local import LocalCompositionNLI
from experiments.nli_paper_control.composed_prenorm import PreNormCompositionNLI
from language_regularisation.common.provenance import write_json
from scripts.nli_composed_lab_train import ARCH

def postnorm_with_unit_embeddings(**architecture):
    model = LocalCompositionNLI(**architecture)
    # Match the pre-norm unit-scale arm's draws while retaining post-norm D.
    with torch.no_grad():
        model.consumer.embedding.mul_(1.0 / 0.02)
        model.consumer.control.embedding.mul_(1.0 / 0.02)
    return model


ARMS = {
    "post_both": (postnorm_with_unit_embeddings, {}),
    "post_small": (LocalCompositionNLI, {}),
    "pre_small": (PreNormCompositionNLI, {}),
    "pre_value": (PreNormCompositionNLI, {"d_value_std": 1.0}),
    "pre_instruction": (PreNormCompositionNLI, {"d_instruction_std": 1.0}),
    "pre_both": (PreNormCompositionNLI, {"d_value_std": 1.0, "d_instruction_std": 1.0}),
}
SYMBOLS = (19, 73, 116, 221, 279, 332, 400, 489)


def examples(device, generator, per_operation):
    length = ARCH["seq_len"]
    x = torch.randint(100, (8, per_operation, length), device=device, generator=generator)
    inc = torch.arange(1, 6, device=device)[:, None, None]
    y = torch.cat(((x[:5] + inc) % 100, x[5:6].flip(-1), x[6:7].roll(-1, -1),
                   x[7:8, :, torch.arange(length, device=device) ^ 1]))
    ids = torch.tensor(SYMBOLS, device=device).repeat_interleave(per_operation)
    z = F.one_hot(ids, 512).float()[:, None]
    return x.reshape(-1, length), z, y.reshape(-1, length)


@torch.no_grad()
def evaluate(model, bank):
    x, z, y = bank
    correct = torch.cat([model.interpret(a, b).argmax(-1) for a, b in
                         zip(x.split(128), z.split(128), strict=True)]).eq(y)
    n = x.shape[0] // 8
    words = correct.all(-1).reshape(8, n).sum(1)
    return {"per_op_exact": words.tolist(), "lists_per_op": n,
            "add_exact": int(words[:5].sum()), "reorder_exact": int(words[5:].sum()),
            "add_token_accuracy": float(correct[:5*n].float().mean())}


def run(out, seed, arms, steps, device):
    validation = examples(device, torch.Generator(device=device).manual_seed(2026120601), 256)
    for name in arms:
        torch.manual_seed(seed)
        model_type, options = ARMS[name]
        model = model_type(**ARCH, **options).to(device)
        opt = torch.optim.Adam(model.consumer.parameters(), lr=0.001)
        rng = torch.Generator(device=device).manual_seed(2026120700 + seed)
        history = {}
        for step in range(1, steps + 1):
            x, z, y = examples(device, rng, 8)
            pi = model.interpret(x, z)
            loss = -pi.gather(-1, y[..., None]).log().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.consumer.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step in (128, 512, 1024, steps):
                history[step] = evaluate(model, validation)
                write_json(out / f"{name}-seed-{seed}.json", dict(seed=seed, arm=name,
                           steps=steps, options=options, symbols=SYMBOLS, history=history))
        print(seed, name, history[steps], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arms", choices=ARMS, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    for seed in args.seeds:
        run(args.output, seed, args.arms, args.steps, args.device)
