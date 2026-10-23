"""Checkpoint-only gradient audit; no source model, optimiser or corpus is modified."""

from __future__ import annotations

import argparse
import copy
import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.object_selection.model import (
    SelectionConsumer,
    SelectionProducer,
)
from experiments.object_selection.run import ROOT
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.training.core import concatenate_records
from language_regularisation.training.regimes import unique_parameters


def tensor_stats(value):
    v = value.detach().double().flatten()
    return {
        "l2": float(v.norm()),
        "rms": float(v.square().mean().sqrt()),
        "max_abs": float(v.abs().max()),
        "zero_fraction": float(v.eq(0).double().mean()),
        "finite": bool(torch.isfinite(v).all()),
        "elements": v.numel(),
    }


def make(saved, device):
    cfg = saved["config"]
    p = SelectionProducer("learned", cfg["slots"], cfg["alphabet"]).to(device)
    c = SelectionConsumer("learned", cfg["slots"], cfg["alphabet"]).to(device)
    p.load_state_dict(saved["producer"])
    c.load_state_dict(saved["consumer"])
    p.eval()
    c.eval()
    return p, c


def audit_batch(p, c, batch):
    p.zero_grad(set_to_none=True)
    c.zero_grad(set_to_none=True)
    captured, activation = {}, {}
    handles = []

    def head_hook(_module, _inputs, output):
        output.retain_grad()
        captured["logits"] = output

    handles.append(p.head.register_forward_hook(head_hook))
    for prefix, model in (("producer", p), ("consumer", c)):
        for name, layer in model.named_modules():
            if isinstance(layer, torch.nn.ReLU):

                def hook(_m, _i, output, key=f"{prefix}.{name}"):
                    activation[key] = float(output.detach().eq(0).float().mean())

                handles.append(layer.register_forward_hook(hook))
    z = p(batch["goal"])
    z.values.retain_grad()
    prediction = c(batch["candidates"], z)
    losses = F.cross_entropy(prediction, batch["target"], reduction="none")
    loss = losses.mean()
    loss.backward()
    for handle in handles:
        handle.remove()
    logits = captured["logits"].detach().reshape_as(z.values)
    probability = logits.softmax(-1)
    g = z.values.grad.detach()
    actual = captured["logits"].grad.reshape_as(z.values)
    expected = probability * (g - (probability * g).sum(-1, keepdim=True))
    params, groups = {}, defaultdict(list)
    for prefix, module in (("producer", p), ("consumer", c)):
        for name, parameter in module.named_parameters():
            key = f"{prefix}.{name}"
            params[key] = {
                "parameter": tensor_stats(parameter),
                "gradient": tensor_stats(parameter.grad) if parameter.grad is not None else None,
            }
            if parameter.grad is not None:
                groups[f"{prefix}.{name.split('.')[0]}"].append(parameter.grad.detach().flatten())
    top = logits.topk(2, dim=-1).values
    row = {
        "loss": float(loss),
        "accuracy": float((prediction.argmax(-1) == batch["target"]).float().mean()),
        "parameters": params,
        "gradient_groups": {k: tensor_stats(torch.cat(v)) for k, v in groups.items()},
        "relu_zero_fraction": activation,
        "upstream_code_gradient": tensor_stats(g),
        "logits_gradient": tensor_stats(actual),
        "chain_rule_max_abs_error": float((actual - expected).abs().max()),
        "max_probability_mean": float(probability.max(-1).values.mean()),
        "probability_over_099": float((probability.max(-1).values > 0.99).float().mean()),
        "probability_over_0999": float((probability.max(-1).values > 0.999).float().mean()),
        "exact_one_probability": float(probability.max(-1).values.eq(1).float().mean()),
        "slot_entropy_nats": (-(probability * probability.clamp_min(1e-38).log()).sum(-1))
        .mean(0)
        .tolist(),
        "slot_top_probability": probability.max(-1).values.mean(0).tolist(),
        "slot_logit_gradient_l2": actual.double().square().sum((0, 2)).sqrt().tolist(),
        "logit_margin_quantiles": torch.quantile(
            (top[..., 0] - top[..., 1]).flatten(),
            torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=logits.device),
        ).tolist(),
        "logit_abs_max": float(logits.abs().max()),
        "softmax_jacobian_trace_mean": float((1 - probability.square().sum(-1)).mean()),
        "temperature_surrogate_only": {},
    }
    for temperature in (1.0, 2.0, 5.0, 10.0, 30.0, 100.0):
        q = (logits.double() / temperature).softmax(-1)
        h = g.double()
        derivative = q * (h - (q * h).sum(-1, keepdim=True)) / temperature
        row["temperature_surrogate_only"][str(temperature)] = tensor_stats(derivative)
    # Forced one-symbol changes test usefulness of messages with the decoder fixed.
    deltas, predicted = [], []
    with torch.no_grad():
        base = losses.detach()
        for slot in range(z.values.shape[1]):
            for offset in (1, 2, 3):
                ids = z.ids[:, slot]
                new_ids = (ids + offset) % 4
                altered = z.values.detach().clone()
                altered[:, slot] = F.one_hot(new_ids, 4).to(altered)
                new_loss = F.cross_entropy(
                    c(batch["candidates"], Program(altered, z.mask)),
                    batch["target"],
                    reduction="none",
                )
                deltas.append(new_loss - base)
                per_example_g = g[:, slot] * len(g)
                predicted.append(
                    per_example_g.gather(1, new_ids[:, None]).squeeze(1)
                    - per_example_g.gather(1, ids[:, None]).squeeze(1)
                )
        actual_changes = torch.stack(deltas, 1)
        predicted_changes = torch.stack(predicted, 1)
        selected = predicted_changes.argmin(1)
        rank = spearmanr(
            actual_changes.cpu().flatten(), predicted_changes.cpu().flatten()
        ).statistic
        nontrivial = actual_changes.abs() > 1e-5
        row["forced_symbol_changes"] = {
            "fraction_examples_with_better_symbol": float(
                (actual_changes.min(1).values < -1e-4).float().mean()
            ),
            "mean_best_loss_change": float(actual_changes.min(1).values.mean()),
            "gradient_selected_change_improves": float(
                (actual_changes.gather(1, selected[:, None]) < -1e-4).float().mean()
            ),
            "sign_agreement_nontrivial": float(
                (actual_changes.sign()[nontrivial] == predicted_changes.sign()[nontrivial])
                .float()
                .mean()
            ),
            "rank_correlation": float(rank) if math.isfinite(rank) else None,
        }
    return row


def loss_and_codes(p, c, batch):
    with torch.no_grad():
        z = p(batch["goal"])
        logits = c(batch["candidates"], z)
        return float(F.cross_entropy(logits, batch["target"])), z.ids.detach().clone()


def step_probe(saved, batch, query, device, optimiser_state, mode):
    p, c = make(saved, device)
    parameters = unique_parameters(p, c)
    optimiser = torch.optim.Adam(parameters, lr=saved["config"]["learning_rate"])
    if optimiser_state is not None:
        optimiser.load_state_dict(copy.deepcopy(optimiser_state))
    before_p = {k: v.detach().clone() for k, v in p.named_parameters()}
    before_c = {k: v.detach().clone() for k, v in c.named_parameters()}
    before, codes = loss_and_codes(p, c, batch)
    before_query, query_codes = loss_and_codes(p, c, query)
    loss = F.cross_entropy(c(batch["candidates"], p(batch["goal"])), batch["target"])
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1)
    if mode == "producer_only":
        for x in c.parameters():
            x.grad = None
    elif mode == "consumer_only":
        for x in p.parameters():
            x.grad = None
    optimiser.step()
    after, after_codes = loss_and_codes(p, c, batch)
    after_query, after_query_codes = loss_and_codes(p, c, query)
    return {
        "mode": mode,
        "optimiser": "saved Adam state" if optimiser_state else "fresh Adam (state unavailable)",
        "before_batch_loss": before,
        "after_batch_loss": after,
        "batch_loss_change": after - before,
        "before_disjoint_training_loss": before_query,
        "after_disjoint_training_loss": after_query,
        "unclipped_gradient_norm": float(norm),
        "producer_parameter_change": tensor_stats(
            torch.cat([(v - before_p[k]).detach().flatten() for k, v in p.named_parameters()])
        ),
        "consumer_parameter_change": tensor_stats(
            torch.cat([(v - before_c[k]).detach().flatten() for k, v in c.named_parameters()])
        ),
        "batch_code_change_fraction": float((codes != after_codes).any(-1).float().mean()),
        "query_code_change_fraction": float(
            (query_codes != after_query_codes).any(-1).float().mean()
        ),
    }


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output / "diagnose_selection_gradients.py")
    dataset = ROOT / "runs/object-selection-20261023-v1/dataset"
    paths = {
        "step6000": ROOT / "runs/object-selection-20261023-v1/campaign/pilot/learned/checkpoint.pt",
        "step30000": ROOT / "runs/object-selection-20261023-longer-v1/checkpoint.pt",
    }
    checkpoint_hashes = {k: digest(p) for k, p in paths.items()}
    recovery_path = ROOT / "runs/object-selection-20261023-longer-v1/recovery.pt"
    recovery = torch.load(recovery_path, map_location="cpu", weights_only=False)
    data = load(dataset, args.device)
    pool = concatenate_records(data["train_fit"], data["train_outer_query"], partition="train_fit")
    rng = np.random.default_rng(231030)
    order = rng.permutation(len(pool))[:1152]
    batches = [pool.batch(order[i : i + 128], args.device) for i in range(0, 1024, 128)]
    query = pool.batch(order[1024:], args.device)
    write_json(
        args.output / "request.json",
        {
            "seed": 231030,
            "batches": 8,
            "batch_size": 128,
            "checkpoint_sha256": checkpoint_hashes,
            "recovery_sha256": digest(recovery_path),
            "dataset_complete_sha256": digest(dataset / "complete.json"),
            "training_record_ids": [pool.record_ids[i] for i in order],
            "scope": "fixed training-only sample; no final tests; all updates on disposable copies",
        },
    )
    report = {}
    for name, path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        for relative, expected in saved["binding"]["sources"].items():
            if digest(ROOT / relative) != expected:
                raise ValueError(f"Changed source: {relative}")
        p, c = make(saved, args.device)
        if module_hash(p) != saved["producer_hash"] or module_hash(c) != saved["consumer_hash"]:
            raise ValueError("Model parameter hash differs")
        if name == "step30000":
            for k, v in recovery["producer"].items():
                if not torch.equal(v, saved["producer"][k]):
                    raise ValueError("Recovery producer differs from final checkpoint")
            for k, v in recovery["consumer"].items():
                if not torch.equal(v, saved["consumer"][k]):
                    raise ValueError("Recovery consumer differs from final checkpoint")
        rows = [audit_batch(p, c, batch) for batch in batches]
        state = recovery["optimiser"] if name == "step30000" else None
        steps = [
            {"batch": i, **step_probe(saved, batch, query, args.device, state, mode)}
            for i, batch in enumerate(batches)
            for mode in ("both", "producer_only", "consumer_only")
        ]
        report[name] = {"gradients": rows, "controlled_steps": steps}
        write_json(args.output / f"{name}.json", report[name])
        print(name, "finished", flush=True)
    if any(digest(p) != checkpoint_hashes[k] for k, p in paths.items()):
        raise RuntimeError("Source checkpoint changed during audit")
    write_json(
        args.output / "complete.json",
        {
            "completed": True,
            "original_checkpoints_unchanged": True,
            "scope": "gradient diagnostics, not a new training condition or final assessment",
        },
    )


if __name__ == "__main__":
    main()
