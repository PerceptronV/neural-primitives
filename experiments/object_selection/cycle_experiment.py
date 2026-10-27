"""Fresh matched 16x8 task-only, expected-cycle and correct-target-cycle runs."""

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


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mode", choices=["baseline", "expected", "correct"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--config", type=Path, default=Path("configs/object_selection/cycle_consistency_24k.json")
    )
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    started = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    cfg.update(
        cycle_mode=args.mode,
        cycle_weight=0.0 if args.mode == "baseline" else cfg["cycle_weight"],
        condition="learned",
        estimator="softmax",
        seed=0,
    )
    if args.smoke:
        cfg.update(joint_updates=8, save_interval=4, diagnostic_interval=4, diagnostic_records=16)
        cfg["lr_schedule"] = {**cfg["lr_schedule"], "warmup_updates": 2}
    binding = request(
        args.output,
        cfg,
        args.dataset,
        "Matched cycle-loss development; fixed endpoint; ID validation only in training",
    )
    try:
        data = load(args.dataset, args.device, final=False)
        p = producer("learned", cfg, 0, args.device)
        c = fresh_consumer(factory("learned", cfg), seed_for("selection-resident", 0), args.device)
        pool = concatenate_records(
            data["train_fit"], data["train_outer_query"], partition="train_fit"
        )
        indices = np.random.RandomState(cfg["diagnostic_seed"]).choice(
            len(pool), cfg["diagnostic_records"], replace=False
        )
        batch = pool.batch(indices, args.device)
        objective = (
            None if args.mode == "baseline" else CycleObjective(args.mode, cfg["cycle_weight"])
        )
        audit = auxiliary_probe(p, c, batch, objective)
        initial = {
            "producer_hash": module_hash(p),
            "consumer_hash": module_hash(c),
            "order_seed": seed_for("task-order", 0),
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
            "seed": 0,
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
            loss_function=objective,
        )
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
