"""Fresh matched task-only and cycle runs with declared architecture and seed."""

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.acquisition import fresh_consumer
from language_regularisation.training.core import concatenate_records

from .continue_training import train_more
from .cycle_consistency import CycleObjective
from .data import digest, load
from .estimator_comparison import GradientProbe, validate
from .run import ROOT, checkpoint, factory, producer, request, status


def auxiliary_probe(p, c, batch, objective):
    """Training-only gradient audit: detached goal targets, differentiable choice."""
    if objective is None:
        return {"mode": "baseline", "cycle_weight": 0}
    z = p(batch["goal"]).validate(hard=True)
    scores = c(batch["candidates"], z)
    task, cycle = objective.components(p, z, scores, batch)
    parameters = list(p.parameters()) + list(c.parameters())
    gp = torch.autograd.grad(cycle, parameters, allow_unused=True)
    assert all(g is None or torch.isfinite(g).all() for g in gp)
    pn = sum(
        g.double().square().sum() for g in gp[: len(list(p.parameters()))] if g is not None
    ).sqrt()
    consumer = [g for g in gp[len(list(p.parameters())) :] if g is not None]
    cn = float(sum(g.double().square().sum() for g in consumer).sqrt()) if consumer else 0.0
    return {
        "mode": objective.mode,
        "cycle_weight": objective.weight,
        "task_loss": float(task.detach()),
        "cycle_loss_mean_token": float(cycle.detach()),
        "cycle_producer_gradient_l2": float(pn),
        "cycle_consumer_gradient_l2": cn,
        "all_gradients_finite": True,
    }


def fresh_models(cfg, device):
    """Construct random models; reject every supported inheritance configuration."""
    forbidden = {"predecessor_checkpoint", "predecessor_recovery", "resume_from", "checkpoint"}
    if forbidden.intersection(cfg) or cfg.get("inherited_updates", 0) != 0:
        raise ValueError("From-scratch experiment cannot inherit a model or optimiser")
    p = producer("learned", cfg, cfg["seed"], device)
    c = fresh_consumer(factory("learned", cfg), seed_for("selection-resident", cfg["seed"]), device)
    return p, c


def calibrate_initial_losses(p, c, pool, cfg, device):
    from .warm_cycle import loss_calibrated_weight

    before = (module_hash(p), module_hash(c))
    count, size = cfg["cycle_calibration_batches"], cfg["batch_size"]
    indices = (
        np.random.RandomState(cfg["cycle_calibration_seed"])
        .choice(len(pool), count * size, replace=False)
        .reshape(count, size)
    )
    p.eval()
    c.eval()
    rows = []
    parameters = list(p.parameters())
    for ix in indices:
        batch = pool.batch(ix, device)
        z = p(batch["goal"]).validate(hard=True)
        scores = c(batch["candidates"], z)
        task, cycle = CycleObjective("expected", 1.0).components(p, z, scores, batch)
        row = {
            "record_ids": [pool.record_ids[int(i)] for i in ix],
            "task_loss": float(task.detach()),
            "cycle_loss": float(cycle.detach()),
        }
        for name, loss in [("task", task), ("cycle", cycle)]:
            gradients = torch.autograd.grad(loss, parameters, retain_graph=True)
            assert all(torch.isfinite(g).all() for g in gradients)
            row[name + "_encoder_gradient_l2"] = float(
                torch.stack([g.double().square().sum() for g in gradients]).sum().sqrt()
            )
        rows.append(row)
    maximum = loss_calibrated_weight(
        [r["task_loss"] for r in rows],
        [r["cycle_loss"] for r in rows],
        cfg["cycle_target_loss_ratio"],
    )
    assert before == (module_hash(p), module_hash(c))
    return {
        "maximum_weight": maximum,
        "rows": rows,
        "producer_hash": before[0],
        "consumer_hash": before[1],
        "optimiser_updates": 0,
        "inherited_updates": 0,
        "initialisation": "random from scratch",
        "partition": "training_pool",
    }


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mode", choices=["baseline", "expected", "correct"])
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--config", type=Path, default=Path("configs/object_selection/cycle_consistency_24k.json")
    )
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    started = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    if not args.calibrate and args.mode is None:
        ap.error("--mode required unless calibrating")
    cfg.update(condition="learned", estimator="softmax")
    cfg.setdefault("seed", 0)
    if type(cfg["seed"]) is not int or cfg["seed"] < 0:
        raise ValueError("Nonnegative integer training seed required")
    if not args.calibrate:
        cfg.update(
            cycle_mode=args.mode,
            cycle_weight=0.0 if args.mode == "baseline" else cfg["cycle_weight"],
        )
    if args.smoke:
        cfg.update(joint_updates=8, save_interval=4, diagnostic_interval=4, diagnostic_records=16)
        cfg["lr_schedule"] = {**cfg["lr_schedule"], "warmup_updates": 2}
        if cfg.get("cycle_schedule") in {"linear_ramp", "contrastive_linear_ramp"}:
            cfg["cycle_ramp_updates"] = 4
        if cfg.get("cycle_schedule") == "delayed_constant":
            cfg["cycle_delay_updates"] = 4
            cfg["snapshot_interval"] = 4
    binding = request(
        args.output,
        cfg,
        args.dataset,
        "Matched cycle-loss development; fixed endpoint; ID validation only in training",
    )
    try:
        data = load(args.dataset, args.device, final=False)
        p, c = fresh_models(cfg, args.device)
        pool = concatenate_records(
            data["train_fit"], data["train_outer_query"], partition="train_fit"
        )
        if args.calibrate:
            calibration = calibrate_initial_losses(p, c, pool, cfg, args.device)
            write_json(args.output / "calibration.json", calibration)
            cfg.update(
                cycle_weight=calibration["maximum_weight"],
                calibration_path=str(args.output / "calibration.json"),
                calibration_sha256=digest(args.output / "calibration.json"),
            )
            write_json(args.output / "calibrated-config.json", cfg)
            status(
                args.output,
                "complete",
                optimiser_updates=0,
                cycle_weight=calibration["maximum_weight"],
            )
            return
        if cfg.get("cycle_schedule") == "linear_ramp":
            assert digest(cfg["calibration_path"]) == cfg["calibration_sha256"]
            calibration = json.loads(Path(cfg["calibration_path"]).read_text())
            assert (module_hash(p), module_hash(c)) == (
                calibration["producer_hash"],
                calibration["consumer_hash"],
            )
            assert calibration["optimiser_updates"] == calibration["inherited_updates"] == 0
            if args.mode != "baseline":
                assert cfg["cycle_weight"] == calibration["maximum_weight"]
        indices = np.random.RandomState(cfg["diagnostic_seed"]).choice(
            len(pool), cfg["diagnostic_records"], replace=False
        )
        batch = pool.batch(indices, args.device)
        objective = (
            None if args.mode == "baseline" else CycleObjective(args.mode, cfg["cycle_weight"])
        )
        if objective is not None and cfg.get("cycle_schedule") == "linear_ramp":
            from .warm_cycle import RampedCycleObjective

            objective = RampedCycleObjective(
                args.mode,
                cfg["cycle_weight"],
                cfg["cycle_ramp_updates"],
                cfg["cycle_initial_fraction"],
            )
        if objective is not None and cfg.get("cycle_objective") == "contrastive":
            from .contrastive_cycle import (
                ContrastiveCycleObjective,
                DelayedContrastiveCycleObjective,
                RampedContrastiveCycleObjective,
            )

            schedule = cfg.get("cycle_schedule")
            options = {}
            objective_class = ContrastiveCycleObjective
            if schedule == "delayed_constant":
                delay = cfg["cycle_delay_updates"]
                if type(delay) is not int or not 0 < delay < cfg["joint_updates"]:
                    raise ValueError("Delay must leave both task-only and auxiliary updates")
                objective_class = DelayedContrastiveCycleObjective
                options["delay_updates"] = delay
            elif schedule == "contrastive_linear_ramp":
                objective_class = RampedContrastiveCycleObjective
                options.update(
                    ramp_updates=cfg["cycle_ramp_updates"],
                    initial_fraction=cfg["cycle_initial_fraction"],
                )
            elif schedule != "constant":
                raise ValueError("Unknown contrastive coefficient schedule")
            objective = objective_class(
                cfg["cycle_weight"], cfg["contrastive_temperature"], p, c,
                cfg["cycle_gradient_clip_ratio"], **options,
            )
        elif objective is not None and cfg.get("cycle_gradient_clip_ratio") is not None:
            from .cycle_gradient_clip import GradientClippedCycleObjective

            if cfg.get("cycle_schedule") != "linear_ramp":
                raise ValueError("Separate cycle-gradient clipping requires the declared ramp")
            objective = GradientClippedCycleObjective(
                args.mode,
                cfg["cycle_weight"],
                cfg["cycle_ramp_updates"],
                cfg["cycle_initial_fraction"],
                p,
                c,
                cfg["cycle_gradient_clip_ratio"],
            )
        audit = auxiliary_probe(p, c, batch, objective)
        initial = {
            "initialisation": "random encoder and decoder from scratch",
            "inherited_updates": 0,
            "initial_adam_age": 0,
            "producer_hash": module_hash(p),
            "consumer_hash": module_hash(c),
            "order_seed": seed_for("task-order", cfg["seed"]),
            "diagnostic_record_ids": [pool.record_ids[int(i)] for i in indices],
            "final_records_evaluated": False,
            "auxiliary_gradient_preflight": audit,
        }
        write_json(args.output / "initial-verification.json", initial)
        standard = GradientProbe(batch)

        def diagnostic(step, p, c):
            row = standard(step, p, c)
            row["cycle_probe"] = auxiliary_probe(p, c, batch, objective)
            row["last_training_batch_components"] = None if objective is None else objective.last
            return row

        settings = {
            "additional_updates": cfg["joint_updates"],
            "seed": cfg["seed"],
            "save_interval": cfg["save_interval"],
            "diagnostic_interval": cfg["diagnostic_interval"],
            "optimiser_initialisation": "fresh Adam from scratch",
        }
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
            diagnostic_callback=diagnostic,
            recovery=None,
            loss_function=objective,
        )
        if objective is not None and hasattr(objective, "history"):
            assert objective.completed == cfg["joint_updates"]
            write_json(args.output / "cycle-batch-history.json", objective.history)
        status(args.output, "end_only_validation")
        validation_started = time.perf_counter()
        report = validate(p, c, data["val_id"], args.output, args.device)
        report.update(
            costs=costs,
            selected_update=cfg["joint_updates"],
            selection=cfg["selection"],
            validation_seconds=time.perf_counter() - validation_started,
            cycle_mode=args.mode,
            cycle_weight=cfg["cycle_weight"],
            passed=report["identity"]["exact_accuracy"] >= cfg["competence_gate"]
            and report["identity"]["exact_accuracy"] - report["no_code"]["exact_accuracy"]
            >= cfg["code_gap_gate"],
        )
        assert all(digest(ROOT / name) == sha for name, sha in binding["sources"].items())
        assert digest(args.dataset / "complete.json") == binding["dataset_complete_sha256"]
        checkpoint(args.output / "checkpoint.pt", p, c, cfg, "learned", report, binding)
        write_json(args.output / "training.json", report)
        status(
            args.output,
            "complete",
            passed=report["passed"],
            total_updates=cfg["joint_updates"],
            run_seconds=time.perf_counter() - started,
        )
    except BaseException:
        status(args.output, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
