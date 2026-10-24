"""Matched hard-channel gradient estimators; development only, with sealed final tests."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from language_regularisation.analysis.interventions import code_statistics, remove_code
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.acquisition import fresh_consumer
from language_regularisation.training.core import concatenate_records

from .continue_training import train_more
from .data import load
from .model import SelectionAdapter
from .run import checkpoint, factory, producer, request, status


class GradientProbe:
    """Fixed training-only batch; autograd.grad leaves optimiser gradients untouched."""

    def __init__(self, batch):
        self.batch = batch
        self.previous = None

    def __call__(self, step, p, c):
        captured, raw = [], []
        handle = p.score_transform.register_forward_hook(lambda _m, _x, y: captured.append(y))
        raw_handle = p.head.register_forward_hook(lambda _m, _x, y: raw.append(y))
        was_training = p.training
        p.eval()  # Deterministic reference gradients; never consume exploration RNG.
        try:
            z = p(self.batch["goal"]).validate(hard=True)
            prediction = c(self.batch["candidates"], z)
            loss = SelectionAdapter().loss(prediction, self.batch)
            named = [(f"producer.{n}", v) for n, v in p.named_parameters()]
            named += [(f"consumer.{n}", v) for n, v in c.named_parameters()]
            gradients = torch.autograd.grad(
                loss, [captured[0], z.values, raw[0], *[v for _, v in named]]
            )
        finally:
            handle.remove()
            raw_handle.remove()
            p.train(was_training)
        score = captured[0].detach().reshape_as(z.values)
        score_grad, code_grad = gradients[0].reshape_as(z.values), gradients[1]
        probabilities = score.softmax(-1)
        expected = (
            code_grad
            if p.estimator == "identity"
            else probabilities * (code_grad - (probabilities * code_grad).sum(-1, keepdim=True))
        )
        error = float((score_grad - expected).abs().max())
        finite = all(bool(torch.isfinite(g).all()) for g in gradients)
        if not finite or error > 1e-6:
            raise RuntimeError("Non-finite or incorrect estimator gradient on training probe")
        ids = z.ids.detach().cpu()
        changed = (
            None if self.previous is None else float((ids != self.previous).any(-1).float().mean())
        )
        self.previous = ids.clone()
        parameter_norms = {n: float(g.double().norm()) for (n, _), g in zip(named, gradients[3:])}
        global_norm = float(
            torch.stack([g.double().square().sum() for g in gradients[3:]]).sum().sqrt()
        )
        top = score.topk(2, dim=-1).values
        return {
            "update": step,
            "scope": "deterministic hard channel; no exploration noise",
            "training_exploration_scale": p.exploration_scale,
            "records": len(ids),
            "loss": float(loss.detach()),
            "accuracy": float((prediction.argmax(-1) == self.batch["target"]).float().mean()),
            "all_gradients_finite": finite,
            "chain_rule_max_abs_error": error,
            "logit_gradient_l2": float(score_grad.double().norm()),
            "score_normalisation": p.score_normalisation,
            "score_scale": p.score_scale,
            "softmax_mean_max_probability": float(probabilities.max(-1).values.mean()),
            "softmax_mean_entropy_bits": float(
                -(probabilities * probabilities.clamp_min(1e-30).log2()).sum(-1).mean()
            ),
            "raw_logit_gradient_l2": float(gradients[2].double().norm()),
            "raw_logit_abs_max": float(raw[0].detach().abs().max()),
            "upstream_code_gradient_l2": float(code_grad.double().norm()),
            "parameter_gradient_l2": parameter_norms,
            "unclipped_parameter_gradient_l2": global_norm,
            "implied_clip_scale_on_probe": min(1.0, 1.0 / (global_norm + 1e-6)),
            "codes_changed_since_previous_probe": changed,
            "logit_abs_max": float(score.abs().max()),
            "median_logit_margin": float((top[..., 0] - top[..., 1]).median()),
            "softmax_confidence_over_099": float(
                (probabilities.max(-1).values > 0.99).float().mean()
            ),
            "softmax_is_diagnostic_only_for_identity": p.estimator == "identity",
        }


class ContinuousGradientProbe:
    """Check real-valued communication gradients without inventing symbol IDs."""

    def __init__(self, batch):
        self.batch = batch

    def __call__(self, step, p, c):
        was_training = p.training
        p.eval()
        try:
            z = p(self.batch["goal"]).validate()
            if z.channel != "continuous":
                raise ValueError("Continuous probe requires continuous communication")
            prediction = c(self.batch["candidates"], z)
            loss = SelectionAdapter().loss(prediction, self.batch)
            named = [(f"producer.{n}", v) for n, v in p.named_parameters()]
            named += [(f"consumer.{n}", v) for n, v in c.named_parameters()]
            gradients = torch.autograd.grad(loss, [z.values, *[v for _, v in named]])
        finally:
            p.train(was_training)
        finite = all(bool(torch.isfinite(g).all()) for g in gradients)
        if not finite:
            raise RuntimeError("Non-finite continuous gradient")
        return {
            "update": step,
            "scope": "continuous real-valued channel; no quantisation",
            "records": len(z.values),
            "loss": float(loss.detach()),
            "accuracy": float((prediction.argmax(-1) == self.batch["target"]).float().mean()),
            "all_gradients_finite": finite,
            "upstream_code_gradient_l2": float(gradients[0].double().norm()),
            "parameter_gradient_l2": {
                n: float(g.double().norm()) for (n, _), g in zip(named, gradients[1:])
            },
            "channel_abs_max": float(z.values.detach().abs().max()),
        }


def validate(p, c, records, output, device):
    if records.partition != "val_id":
        raise ValueError("Estimator development evaluates ID validation only")
    predictions = {"identity": [], "no_code": []}
    targets, programs = [], []
    p.eval()
    c.eval()
    with torch.no_grad():
        for start in range(0, len(records), 128):
            batch = records.batch(slice(start, start + 128), device)
            z = p(batch["goal"]).validate(hard=True)
            programs.append(z.detached())
            targets.extend(batch["target"].cpu().tolist())
            for name, code in (("identity", z), ("no_code", remove_code(z))):
                predictions[name].extend(c(batch["candidates"], code).argmax(-1).cpu().tolist())
    target = np.asarray(targets)
    arrays = {"target": target}
    result = {}
    for name, predicted in predictions.items():
        predicted = np.asarray(predicted)
        correct = predicted == target
        arrays[f"{name}_predicted"], arrays[f"{name}_correct"] = predicted, correct
        result[name] = {
            "correct": int(correct.sum()),
            "records": len(target),
            "exact_accuracy": float(correct.mean()),
        }
    np.savez_compressed(output / "validation-trials.npz", **arrays)
    write_json(output / "validation-records.json", list(records.record_ids))
    z = Program(
        torch.cat([z.values for z in programs]),
        torch.cat([z.mask for z in programs]),
        programs[0].channel,
    )
    result["channel"] = z.channel
    result["code_usage"] = code_statistics(z) if z.channel == "discrete" else None
    return result


def main():
    run_started = time.perf_counter()
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/object_selection/identity_ste_v1.json")
    )
    parser.add_argument("--estimator", choices=("softmax", "identity"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--condition", choices=("learned", "continuous"), default="learned")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_text())
    if args.seed not in cfg["generator_seeds"] or args.estimator not in cfg["estimators"]:
        raise ValueError("Unregistered seed/estimator")
    if args.condition not in cfg.get("conditions", ["learned"]):
        raise ValueError("Unregistered channel condition")
    if args.condition == "continuous" and (args.estimator != "softmax" or cfg.get("exploration")):
        raise ValueError("Continuous control has no discrete estimator or exploration")
    cfg = {**cfg, "estimator": args.estimator, "seed": args.seed, "condition": args.condition}
    if args.condition == "continuous":
        cfg.update(score_normalisation=None, score_scale=1.0)

    binding = request(
        args.output,
        cfg,
        args.dataset,
        "matched resident channel/estimator development; final tests sealed",
    )
    try:
        status(args.output, "verifying_dataset")
        data = load(args.dataset, args.device, final=False)
        p = producer(args.condition, cfg, args.seed, args.device)
        c = fresh_consumer(
            factory(args.condition, cfg), seed_for("selection-resident", args.seed), args.device
        )
        pool = concatenate_records(
            data["train_fit"], data["train_outer_query"], partition="train_fit"
        )
        indices = np.random.RandomState(cfg["diagnostic_seed"]).choice(
            len(pool), cfg["diagnostic_records"], replace=False
        )
        write_json(
            args.output / "initial-verification.json",
            {
                "producer_hash": module_hash(p),
                "consumer_hash": module_hash(c),
                "order_seed": seed_for("task-order", args.seed),
                "diagnostic_record_ids": [pool.record_ids[int(i)] for i in indices],
                "final_records_evaluated": False,
            },
        )
        settings = {
            "additional_updates": cfg["joint_updates"],
            "seed": args.seed,
            "save_interval": cfg["save_interval"],
            "diagnostic_interval": cfg["diagnostic_interval"],
            "optimiser_initialisation": "fresh Adam from scratch",
        }
        setup_seconds = time.perf_counter() - run_started
        costs = train_more(
            p,
            c,
            pool,
            cfg,
            settings,
            args.device,
            args.output,
            binding,
            {"updates": 0},
            diagnostic_callback=(
                GradientProbe if args.condition == "learned" else ContinuousGradientProbe
            )(pool.batch(indices, args.device)),
        )
        status(args.output, "end_only_validation")
        started = time.perf_counter()
        report = validate(p, c, data["val_id"], args.output, args.device)
        report.update(
            costs=costs,
            setup_seconds=setup_seconds,
            selected_update=cfg["joint_updates"],
            selection=cfg["selection"],
            validation_seconds=time.perf_counter() - started,
            passed=report["identity"]["exact_accuracy"] >= cfg["competence_gate"]
            and report["identity"]["exact_accuracy"] - report["no_code"]["exact_accuracy"]
            >= cfg["code_gap_gate"],
        )
        checkpoint(args.output / "checkpoint.pt", p, c, cfg, args.condition, report, binding)
        write_json(args.output / "training.json", report)
        status(
            args.output,
            "complete",
            passed=report["passed"],
            total_updates=cfg["joint_updates"],
            run_seconds_excluding_imports=time.perf_counter() - run_started,
        )
    except BaseException as exc:
        status(
            args.output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()
