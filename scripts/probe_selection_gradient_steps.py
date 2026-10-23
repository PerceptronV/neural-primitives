"""Bounded counterfactual steps on disposable copies; never a training continuation."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.object_selection.run import ROOT
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import write_json
from language_regularisation.training.core import concatenate_records
from language_regularisation.training.regimes import unique_parameters
from scripts.diagnose_selection_gradients import loss_and_codes, make, tensor_stats


def probe(saved, state, batch, query, device, temperature, lr_scale):
    p, c = make(saved, device)
    params = unique_parameters(p, c)
    optimiser = torch.optim.Adam(params, lr=saved["config"]["learning_rate"])
    if state is not None:
        optimiser.load_state_dict(copy.deepcopy(state))
    for group in optimiser.param_groups:
        group["lr"] *= lr_scale
    before_p = {k: v.detach().clone() for k, v in p.named_parameters()}
    before, before_codes = loss_and_codes(p, c, batch)
    before_query, before_query_codes = loss_and_codes(p, c, query)
    logits = p.head(p.vision(batch["goal"])).reshape(-1, 3, 4)
    logits.retain_grad()
    probabilities = (logits / temperature).softmax(-1)
    hard = F.one_hot(logits.argmax(-1), 4).to(probabilities)
    code = hard - probabilities.detach() + probabilities
    z = Program(code, torch.ones(code.shape[:2], dtype=torch.bool, device=device)).validate(
        hard=True
    )
    loss = F.cross_entropy(c(batch["candidates"], z), batch["target"])
    loss.backward()
    logit_gradient = tensor_stats(logits.grad)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, 1)
    # Only change the producer: isolate discrete-interface learning from decoder updates.
    for parameter in c.parameters():
        parameter.grad = None
    optimiser.step()
    after, after_codes = loss_and_codes(p, c, batch)
    after_query, after_query_codes = loss_and_codes(p, c, query)
    return {
        "temperature": temperature,
        "lr_scale": lr_scale,
        "optimiser_state": "restored" if state else "fresh",
        "baseline_hard_loss": before,
        "temperature_hard_loss": float(loss.detach()),
        "hard_loss_difference_before_step": float(loss.detach()) - before,
        "logit_gradient": logit_gradient,
        "unclipped_global_norm": float(grad_norm),
        "producer_update_l2": tensor_stats(
            torch.cat([(v - before_p[k]).detach().flatten() for k, v in p.named_parameters()])
        )["l2"],
        "batch_loss_change": after - before,
        "disjoint_training_loss_change": after_query - before_query,
        "batch_code_change": float((before_codes != after_codes).any(-1).float().mean()),
        "disjoint_code_change": float(
            (before_query_codes != after_query_codes).any(-1).float().mean()
        ),
    }


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = "cuda:0"
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    data = load(ROOT / "runs/object-selection-20261023-v1/dataset", device)
    pool = concatenate_records(data["train_fit"], data["train_outer_query"], partition="train_fit")
    order = np.random.default_rng(231030).permutation(len(pool))[:1152]
    batches = [pool.batch(order[i : i + 128], device) for i in range(0, 1024, 128)]
    query = pool.batch(order[1024:], device)
    rows = []
    paths = {
        "step6000": ROOT / "runs/object-selection-20261023-v1/campaign/pilot/learned/checkpoint.pt",
        "step30000": ROOT / "runs/object-selection-20261023-longer-v1/checkpoint.pt",
    }
    checksums = {k: digest(p) for k, p in paths.items()}
    for name, path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        state = None
        if name == "step30000":
            state = torch.load(path.parent / "recovery.pt", map_location="cpu", weights_only=False)[
                "optimiser"
            ]
        choices = (
            ((1.0, 1.0), (1.0, 0.1), (1.0, 0.01))
            if name == "step6000"
            else ((1.0, 1.0), (5.0, 1.0), (10.0, 1.0), (10.0, 0.1))
        )
        for temperature, lr in choices:
            for index, batch in enumerate(batches):
                rows.append(
                    {
                        "checkpoint": name,
                        "batch": index,
                        **probe(saved, state, batch, query, device, temperature, lr),
                    }
                )
    write_json(
        args.output / "results.json",
        {
            "seed": 231030,
            "rows": rows,
            "checkpoint_sha256": checksums,
            "scope": "single producer-only steps, training data only; no model saved",
        },
    )
    if any(digest(path) != checksums[k] for k, path in paths.items()):
        raise RuntimeError("A source checkpoint changed")


if __name__ == "__main__":
    main()
