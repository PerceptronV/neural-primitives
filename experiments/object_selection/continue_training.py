"""User-authorised task-only warm start; preserves the failed predecessor and final tests."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.analysis.interventions import code_statistics, remove_code
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import (
    frozen_values,
    module_hash,
    seed_for,
    write_json,
)
from language_regularisation.training.acquisition import evaluate
from language_regularisation.training.core import BatchSchedule, concatenate_records
from language_regularisation.training.regimes import unique_parameters

from .data import digest, load
from .model import SelectionAdapter
from .run import ROOT, checkpoint, development_analysis, factory, producer, request, status


def verify_parent(saved, dataset):
    if saved["condition"] != "learned" or saved["consumer"] is None:
        raise ValueError("Continuation requires a learned producer and resident consumer")
    if saved["binding"]["dataset_complete_sha256"] != digest(Path(dataset) / "complete.json"):
        raise ValueError("Predecessor dataset binding differs")
    for relative, expected in saved["binding"]["sources"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Predecessor source changed: {relative}")
    if saved["training"]["selected_update"] != saved["config"]["joint_updates"]:
        raise ValueError("Expected the predecessor's final selected joint checkpoint")


def update_learning_rate(cfg, step, total):
    """Rate applied BEFORE the one-based update; no implicit scheduler off-by-one."""
    if not 1 <= step <= total:
        raise ValueError("Learning-rate update must be inside the declared budget")
    peak = cfg["learning_rate"]
    spec = cfg.get("lr_schedule")
    if spec is None:
        return peak
    if spec.get("name") != "warmup_cosine":
        raise ValueError("Unknown selection learning-rate schedule")
    warmup, final_ratio = spec["warmup_updates"], spec["final_ratio"]
    if not isinstance(warmup, int) or not 1 <= warmup < total or not 0 <= final_ratio <= 1:
        raise ValueError("Invalid warmup/cosine schedule bounds")
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return peak * (final_ratio + (1 - final_ratio) * (1 + math.cos(math.pi * progress)) / 2)


def exploration_scale(cfg, step, total):
    """Cosine noise annealing, then explicitly deterministic consolidation."""
    spec = cfg.get("exploration")
    if spec is None:
        return 0.0
    end, scale = spec.get("anneal_updates"), spec.get("initial_scale")
    if (
        spec.get("name") not in ("annealed_gumbel", "annealed_gaussian")
        or spec.get("relaxation_temperature", 1.0) != 1.0
        or not isinstance(end, int)
        or not 1 < end < total
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0
        or not 1 <= step <= total
    ):
        raise ValueError("Invalid exploration schedule")
    if step >= end:
        return 0.0
    return scale * (1 + math.cos(math.pi * (step - 1) / (end - 1))) / 2


def train_more(
    p,
    c,
    pool,
    cfg,
    settings,
    device,
    output,
    binding,
    inherited,
    *,
    diagnostic_callback=None,
    recovery=None,
    loss_function=None,
):
    """Adam/clip with optional declared loss callback; task-only by default."""
    if (
        settings["additional_updates"] < 1
        or min(settings["save_interval"], settings["diagnostic_interval"]) < 1
    ):
        raise ValueError("Positive continuation and recording budgets required")
    snapshot_interval = cfg.get("snapshot_interval")
    if snapshot_interval is not None and (
        type(snapshot_interval) is not int
        or snapshot_interval < 1
        or snapshot_interval % settings["save_interval"] != 0
    ):
        raise ValueError("snapshot_interval must be a positive multiple of save_interval")
    pool.assert_inner()
    adapter = SelectionAdapter()
    parameters = unique_parameters(p, c)
    total = settings["additional_updates"]
    optimiser = torch.optim.Adam(parameters, lr=update_learning_rate(cfg, 1, total))
    exploration_scale(cfg, 1, total)  # Validate before any optimiser update.
    if cfg.get("exploration") is not None:
        if p.condition != "learned" or p.estimator != "softmax":
            raise ValueError("Exploration requires the learned softmax estimator")
        p.exploration_family = cfg["exploration"]["name"].removeprefix("annealed_")
        p.exploration_generator = torch.Generator(device=device).manual_seed(
            seed_for("selection-exploration", settings["seed"])
        )
    schedule = BatchSchedule(len(pool), cfg["batch_size"], seed_for("task-order", settings["seed"]))
    seen = set()
    if recovery is not None:
        if cfg.get("exploration") or recovery["exploration"]["configuration"]:
            raise ValueError("Recovery continuation currently requires no exploration")
        if recovery["total_update"] != inherited["updates"]:
            raise ValueError("Recovery inherited update count differs")
        state = recovery["schedule"]
        if state["size"] != len(pool) or state["batch_size"] != cfg["batch_size"]:
            raise ValueError("Recovery sampler dimensions differ")
        if recovery["settings"]["seed"] != settings["seed"]:
            raise ValueError("Recovery sampler seed differs")
        for name, model in (("producer", p), ("consumer", c)):
            actual, expected = model.state_dict(), recovery[name]
            if actual.keys() != expected.keys() or any(
                not torch.equal(t.detach().cpu(), expected[k].cpu()) for k, t in actual.items()
            ):
                raise ValueError("Models differ from recovery parameters")
        optimiser.load_state_dict(recovery["optimiser"])
        for group in optimiser.param_groups:
            group["lr"] = update_learning_rate(cfg, 1, total)
        schedule.order = state["order"].clone().cpu()
        schedule.offset = state["offset"]
        schedule.rng.set_state(state["rng"].cpu())
        seen = set(recovery["seen_examples"])
        torch.set_rng_state(recovery["torch_rng"].cpu())
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all([s.cpu() for s in recovery["cuda_rng"]])
    started = time.perf_counter()
    trace = []

    def probe(step):
        count = min(1120, len(pool))
        programs = []
        correct = target_agreements = distractor_collisions = 0
        consumer_training = c.training
        c.eval()
        with frozen_values(p, detach=True):
            for start in range(0, count, 128):
                batch = pool.batch(slice(start, min(start + 128, count)), device)
                goal = adapter.produce(p, batch).detached()
                programs.append(goal)
                correct += int(adapter.exact_matches(adapter.predict(c, batch, goal), batch).sum())
                if goal.channel == "discrete":
                    candidate_codes = p(batch["candidates"].flatten(0, 1)).ids.reshape(
                        len(goal.values), batch["candidates"].shape[1], -1
                    )
                    matches = (candidate_codes == goal.ids[:, None]).all(-1)
                    target_agreements += int(matches.gather(1, batch["target"][:, None]).sum())
                    matches.scatter_(1, batch["target"][:, None], False)
                    distractor_collisions += int(matches.any(-1).sum())
        c.train(consumer_training)
        z = Program(
            torch.cat([z.values for z in programs]),
            torch.cat([z.mask for z in programs]),
            programs[0].channel,
        )
        discrete = z.channel == "discrete"
        row = {
            "exploration_scale": p.exploration_scale,
            "learning_rate": optimiser.param_groups[0]["lr"],
            "additional_update": step,
            "total_update": inherited["updates"] + step,
            "probe_partition": "training_pool",
            "record_count": count,
            "task_count": len(set(pool.task_ids[:count])),
            "usage": code_statistics(z) if discrete else None,
            "channel": z.channel,
            "training_probe_accuracy": correct / count,
            "target_render_code_agreement": target_agreements / count if discrete else None,
            "any_distractor_code_collision": distractor_collisions / count if discrete else None,
            "collision_definition": "same producer applied independently to goal/candidate images"
            if discrete
            else "not applicable to continuous channels",
        }
        if diagnostic_callback is not None:
            row["gradient_diagnostic"] = diagnostic_callback(step, p, c)
        trace.append(row)
        write_json(output / "training-code-usage.json", trace)

    probe(0)
    with FlopCounterMode(display=False) as counter:
        for step in range(1, settings["additional_updates"] + 1):
            for group in optimiser.param_groups:
                group["lr"] = update_learning_rate(cfg, step, total)
            p.exploration_scale = exploration_scale(cfg, step, total)
            p.train()
            c.train()
            indices = schedule.next()
            seen.update(pool.example_ids[int(i)] for i in indices)
            batch = pool.batch(indices, device)
            optimiser.zero_grad(set_to_none=True)
            program = adapter.produce(p, batch).validate(hard=True)
            prediction = adapter.predict(c, batch, program)
            loss = (
                adapter.loss(prediction, batch)
                if loss_function is None
                else loss_function(p, program, prediction, batch)
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite continuation loss")
            if loss_function is not None and callable(getattr(loss_function, "backward", None)):
                loss_function.backward(loss)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1)
            optimiser.step()
            if step % settings["diagnostic_interval"] == 0:
                probe(step)
            if step % 100 == 0:
                status(
                    output,
                    "training",
                    additional_update=step,
                    total_update=inherited["updates"] + step,
                    loss=float(loss.detach()),
                    learning_rate=optimiser.param_groups[0]["lr"],
                    exploration_scale=p.exploration_scale,
                    requested_additional_updates=settings["additional_updates"],
                )
            if step % settings["save_interval"] == 0 or step == settings["additional_updates"]:
                state = {
                    "producer": p.state_dict(),
                    "consumer": c.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "additional_update": step,
                    "total_update": inherited["updates"] + step,
                    "binding": binding,
                    "settings": settings,
                    "model_config": cfg,
                    "exploration": {
                        "configuration": cfg.get("exploration"),
                        "scale": p.exploration_scale,
                        "family": p.exploration_family,
                        "noise_variance_at_unit_scale": math.pi**2 / 6,
                        "completed_updates": step,
                        "rng_state": p.exploration_generator.get_state()
                        if p.exploration_generator is not None
                        else None,
                    },
                    "learning_rate_schedule": {
                        "configuration": cfg.get("lr_schedule", {"name": "constant"}),
                        "completed_updates": step,
                        "total_updates": total,
                        "applied_learning_rate": optimiser.param_groups[0]["lr"],
                        "next_learning_rate": update_learning_rate(cfg, step + 1, total)
                        if step < total
                        else None,
                    },
                    "schedule": {
                        "order": schedule.order,
                        "offset": schedule.offset,
                        "rng": schedule.rng.get_state(),
                        "size": schedule.size,
                        "batch_size": schedule.batch_size,
                    },
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else [],
                    "seen_examples": sorted(seen),
                    "code_trace": trace,
                    "elapsed_seconds": time.perf_counter() - started,
                    "flops": int(counter.get_total_flops()),
                    "inherited_costs": inherited,
                }
                temporary = output / "recovery.tmp"
                torch.save(state, temporary)
                temporary.replace(output / "recovery.pt")
                if snapshot_interval is not None and step % snapshot_interval == 0:
                    archive = output / f"recovery-step-{inherited['updates'] + step}.pt"
                    if archive.exists():
                        raise FileExistsError(archive)
                    archive_tmp = archive.with_suffix(".tmp")
                    shutil.copyfile(output / "recovery.pt", archive_tmp)
                    archive_tmp.replace(archive)
        return {
            "updates": settings["additional_updates"],
            "total_updates": inherited["updates"] + settings["additional_updates"],
            "examples_seen": settings["additional_updates"] * cfg["batch_size"],
            "distinct_examples": len(seen),
            "inherited_costs": inherited,
            "elapsed_seconds": time.perf_counter() - started,
            "flops": int(counter.get_total_flops()),
            "flops_basis": "Supported PyTorch operators; unsupported operators uncounted",
            "optimiser_initialisation": settings["optimiser_initialisation"],
            "learning_rate_schedule": cfg.get("lr_schedule", {"name": "constant"}),
            "first_learning_rate": update_learning_rate(cfg, 1, total),
            "last_learning_rate": optimiser.param_groups[0]["lr"],
        }


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/object_selection/longer_v1.json")
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    verify_parent(saved, args.dataset)
    settings = json.loads(args.config.read_text())
    cfg = saved["config"]
    binding = request(
        args.output,
        {
            **settings,
            "model_config": cfg,
            "predecessor_checkpoint": str(args.checkpoint.resolve()),
            "predecessor_sha256": digest(args.checkpoint),
        },
        args.dataset,
        "additional task-only training; fresh Adam warm start",
    )
    try:
        data = load(args.dataset, args.device)
        p = producer("learned", cfg, settings["seed"], args.device)
        c = factory("learned", cfg)().to(args.device)
        p.load_state_dict(saved["producer"])
        c.load_state_dict(saved["consumer"])
        if module_hash(p) != saved["producer_hash"] or module_hash(c) != saved["consumer_hash"]:
            raise ValueError("Loaded predecessor parameter hashes differ")
        write_json(
            args.output / "initial-verification.json",
            {
                "producer_hash": module_hash(p),
                "consumer_hash": module_hash(c),
                "inherited_updates": saved["training"]["selected_update"],
                "dataset_verified": True,
                "final_records_evaluated": False,
            },
        )
        pool = concatenate_records(
            data["train_fit"], data["train_outer_query"], partition="train_fit"
        )
        costs = train_more(
            p, c, pool, cfg, settings, args.device, args.output, binding, saved["training"]["costs"]
        )
        status(args.output, "end_only_validation")
        started = time.perf_counter()
        identity = evaluate(p, c, SelectionAdapter(), data["val_id"], 128, args.device)
        no_code = evaluate(
            p, c, SelectionAdapter(transform=remove_code), data["val_id"], 128, args.device
        )
        development_analysis(
            args.output / "development-analysis.json", cfg, p, c, data, args.device
        )
        # Retain every validation prediction, including incorrect selections.
        predictions, targets = [], []
        c.eval()
        with frozen_values(p, detach=True):
            for start in range(0, len(data["val_id"]), 128):
                batch = data["val_id"].batch(slice(start, start + 128), args.device)
                logits = SelectionAdapter().predict(c, batch, p(batch["goal"]))
                predictions.extend(logits.argmax(-1).cpu().tolist())
                targets.extend(batch["target"].cpu().tolist())
        np.savez_compressed(
            args.output / "validation-trials.npz",
            predicted=predictions,
            target=targets,
            correct=np.array(predictions) == targets,
        )
        write_json(args.output / "validation-records.json", list(data["val_id"].record_ids))
        report = {
            "identity": identity,
            "no_code": no_code,
            "costs": costs,
            "validation_seconds": time.perf_counter() - started,
            "selected_update": costs["total_updates"],
            "selection": settings["selection"],
            "passed": identity["exact_accuracy"] >= cfg["competence_gate"]
            and identity["exact_accuracy"] - no_code["exact_accuracy"] >= cfg["code_gap_gate"],
        }
        checkpoint(args.output / "checkpoint.pt", p, c, cfg, "learned", report, binding)
        write_json(args.output / "training.json", report)
        status(
            args.output, "complete", passed=report["passed"], total_updates=costs["total_updates"]
        )
    except BaseException as exc:
        status(
            args.output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()
