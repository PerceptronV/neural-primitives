"""Verified pretrained continuation with training-calibrated ramped cycle loss."""

import argparse
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.core import concatenate_records

from .continue_training import train_more
from .cycle_consistency import CycleObjective
from .cycle_experiment import auxiliary_probe
from .data import digest, load
from .estimator_comparison import GradientProbe, validate
from .run import ROOT, checkpoint, factory, producer, request, status


def ramp_weight(step, maximum, updates):
    if type(step) is not int or step < 1 or type(updates) is not int or updates < 2:
        raise ValueError("Positive step and at least two ramp updates required")
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("Positive finite maximum weight required")
    return maximum * min(1.0, (step - 1) / (updates - 1))


def calibrated_weight(task_norms, auxiliary_norms, cap, ratio):
    values = [*task_norms, *[x for row in auxiliary_norms for x in row]]
    if (
        not task_norms
        or not auxiliary_norms
        or any(len(row) != len(task_norms) for row in auxiliary_norms)
    ):
        raise ValueError("Matched nonempty calibration batches required")
    if any(not math.isfinite(x) or x < 0 for x in values) or not all(
        math.isfinite(x) and x > 0 for x in [cap, ratio]
    ):
        raise ValueError("Invalid calibration norms or bounds")
    rms = lambda row: math.sqrt(sum(x * x for x in row) / len(row))
    task = rms(task_norms)
    aux = max(map(rms, auxiliary_norms))
    if task <= 0 or aux <= 0:
        raise ValueError("Positive task and auxiliary gradients required")
    return min(cap, ratio * task / aux)


def loss_calibrated_weight(task_losses, cycle_losses, ratio):
    """Fixed coefficient from mean losses; no clipping or online adaptation."""
    if not task_losses or len(task_losses) != len(cycle_losses):
        raise ValueError("Matched nonempty loss batches required")
    if any(not math.isfinite(x) or x < 0 for x in [*task_losses, *cycle_losses]):
        raise ValueError("Finite nonnegative losses required")
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Positive finite loss ratio required")
    task, cycle = sum(task_losses), sum(cycle_losses)
    if task <= 0 or cycle <= 0:
        raise ValueError("Positive mean losses required")
    return ratio * task / cycle


class RampedCycleObjective(CycleObjective):
    def __init__(self, mode, maximum, ramp_updates, initial_fraction=0.0):
        if not math.isfinite(initial_fraction) or not 0 <= initial_fraction <= 1:
            raise ValueError("Initial fraction must be in [0, 1]")
        self.initial_fraction = initial_fraction
        self.history = []
        ramp_weight(1, maximum, ramp_updates)
        super().__init__(mode, maximum)
        self.maximum, self.ramp_updates, self.completed = maximum, ramp_updates, 0
        self.weight = maximum * initial_fraction

    def __call__(self, p, program, prediction, batch):
        self.completed += 1
        self.weight = self.maximum * self.initial_fraction + ramp_weight(
            self.completed, self.maximum, self.ramp_updates
        ) * (1 - self.initial_fraction)
        loss = super().__call__(p, program, prediction, batch)
        self.last.update(
            cycle_weight=self.weight,
            additional_update=self.completed,
            weighted_cycle_to_task_ratio=(
                self.last["weighted_cycle_loss"] / self.last["task_loss"]
                if self.last["task_loss"] > 0 else None
            ),
        )
        self.history.append(dict(self.last))
        return loss


def verify_parent_states(saved, recovery, cfg):
    if (
        saved["condition"] != "learned"
        or saved["training"]["selected_update"] != cfg["inherited_updates"]
    ):
        raise ValueError("Expected the declared trained discrete parent")
    if recovery["total_update"] != cfg["inherited_updates"]:
        raise ValueError("Parent recovery age differs")
    for key in [
        "slots",
        "alphabet",
        "batch_size",
        "seed",
        "score_normalisation",
        "score_scale",
        "estimator",
    ]:
        if saved["config"][key] != cfg[key]:
            raise ValueError(f"Inherited recipe mismatch: {key}")
    for part in ["producer", "consumer"]:
        if saved[part].keys() != recovery[part].keys() or any(
            not torch.equal(v, recovery[part][k]) for k, v in saved[part].items()
        ):
            raise ValueError("Checkpoint and optimiser recovery models differ")
    ages = [int(s["step"]) for s in recovery["optimiser"]["state"].values()]
    if not ages or set(ages) != {cfg["inherited_updates"]}:
        raise ValueError("Unexpected inherited Adam ages")


def load_parent(cfg, dataset, device):
    path = Path(cfg["predecessor_checkpoint"])
    recovery_path = Path(cfg["predecessor_recovery"])
    if digest(path) != cfg["predecessor_sha256"]:
        raise ValueError("Parent checkpoint hash differs")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    recovery = torch.load(recovery_path, map_location="cpu", weights_only=False)
    verify_parent_states(saved, recovery, cfg)
    if saved["binding"]["dataset_complete_sha256"] != digest(dataset / "complete.json"):
        raise ValueError("Parent corpus differs")
    differences = []
    for name, sha in saved["binding"]["sources"].items():
        assert digest(path.parent / "sources" / name) == sha
        if digest(ROOT / name) != sha:
            if name != "experiments/object_selection/continue_training.py":
                raise ValueError(f"Parent inference source differs: {name}")
            differences.append(name)
    p = producer("learned", cfg, 0, device)
    c = factory("learned", cfg)().to(device)
    p.load_state_dict(saved["producer"])
    c.load_state_dict(saved["consumer"])
    p.eval()
    c.eval()
    assert module_hash(p) == saved["producer_hash"] and module_hash(c) == saved["consumer_hash"]
    return (
        p,
        c,
        saved,
        recovery,
        {
            "checkpoint_sha256": digest(path),
            "recovery_sha256": digest(recovery_path),
            "historical_source_differences": differences,
        },
    )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mode", choices=["baseline", "expected", "correct"])
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    started = time.perf_counter()
    cfg = json.loads(args.config.read_text())
    if not args.calibrate and not args.mode:
        ap.error("--mode required for training")
    if args.smoke:
        cfg.update(
            additional_updates=8,
            joint_updates=cfg["inherited_updates"] + 8,
            save_interval=4,
            diagnostic_interval=4,
            diagnostic_records=16,
            cycle_ramp_updates=4,
        )
        cfg["lr_schedule"] = {**cfg["lr_schedule"], "warmup_updates": 2}
    if args.mode:
        cfg.update(
            cycle_mode=args.mode,
            cycle_weight=0.0 if args.mode == "baseline" else cfg["cycle_weight"],
        )
    binding = request(
        args.output,
        cfg,
        args.dataset,
        "Pretrained cycle calibration"
        if args.calibrate
        else "Matched warm continuation with ramped auxiliary loss",
    )
    try:
        p, c, saved, recovery, parent = load_parent(cfg, args.dataset, args.device)
        data = load(args.dataset, args.device, final=False)
        pool = concatenate_records(
            data["train_fit"], data["train_outer_query"], partition="train_fit"
        )
        if args.calibrate:
            count = cfg["cycle_calibration_batches"]
            size = cfg["batch_size"]
            indices = (
                np.random.RandomState(cfg["cycle_calibration_seed"])
                .choice(len(pool), count * size, replace=False)
                .reshape(count, size)
            )
            task_norms = []
            aux_norms = {"expected": [], "correct": []}
            rows = []
            parameters = list(p.parameters())
            norm = lambda grads: float(
                torch.stack([g.double().square().sum() for g in grads]).sum().sqrt()
            )
            for idx in indices:
                batch = pool.batch(idx, args.device)
                z = p(batch["goal"]).validate(hard=True)
                scores = c(batch["candidates"], z)
                task = torch.nn.functional.cross_entropy(scores, batch["target"])
                grads = torch.autograd.grad(task, parameters, retain_graph=True)
                assert all(torch.isfinite(g).all() for g in grads)
                task_norms.append(norm(grads))
                row = {
                    "record_ids": [pool.record_ids[int(i)] for i in idx],
                    "task_loss": float(task.detach()),
                    "task_encoder_gradient_l2": task_norms[-1],
                }
                for mode, norms in aux_norms.items():
                    _, aux = CycleObjective(mode, 1.0).components(p, z, scores, batch)
                    grads = torch.autograd.grad(aux, parameters, retain_graph=True)
                    assert all(torch.isfinite(g).all() for g in grads)
                    norms.append(norm(grads))
                    row[mode] = {
                        "cycle_loss": float(aux.detach()),
                        "encoder_gradient_l2": norms[-1],
                    }
                rows.append(row)
            if cfg.get("cycle_calibration_method") == "mean_loss_ratio":
                maximum = loss_calibrated_weight(
                    [row["task_loss"] for row in rows],
                    [row["expected"]["cycle_loss"] for row in rows],
                    cfg["cycle_target_loss_ratio"],
                )
            else:
                maximum = calibrated_weight(
                    task_norms,
                    list(aux_norms.values()),
                    cfg["cycle_weight_cap"],
                    cfg["cycle_gradient_ratio_cap"],
                )
            assert (
                module_hash(p) == saved["producer_hash"]
                and module_hash(c) == saved["consumer_hash"]
            )
            calibration = {
                "maximum_weight": maximum,
                "rows": rows,
                "parent": parent,
                "partition": "training_pool",
                "optimiser_updates": 0,
                "sources": binding["sources"],
            }
            write_json(args.output / "calibration.json", calibration)
            cfg.update(
                cycle_weight=maximum,
                calibration_path=str(args.output / "calibration.json"),
                calibration_sha256=digest(args.output / "calibration.json"),
            )
            write_json(args.output / "calibrated-config.json", cfg)
            status(args.output, "complete", cycle_weight=maximum)
            return
        calibration_path = Path(cfg["calibration_path"])
        assert digest(calibration_path) == cfg["calibration_sha256"]
        calibration = json.loads(calibration_path.read_text())
        assert calibration["parent"] == parent
        if args.mode != "baseline":
            assert cfg["cycle_weight"] == calibration["maximum_weight"]
        indices = np.random.RandomState(cfg["diagnostic_seed"]).choice(
            len(pool), cfg["diagnostic_records"], replace=False
        )
        batch = pool.batch(indices, args.device)
        objective = (
            None
            if args.mode == "baseline"
            else RampedCycleObjective(
                args.mode, cfg["cycle_weight"], cfg["cycle_ramp_updates"],
                cfg.get("cycle_initial_fraction", 0.0),
            )
        )
        initial = {
            "producer_hash": module_hash(p),
            "consumer_hash": module_hash(c),
            "order_seed": seed_for("task-order", 0),
            "diagnostic_record_ids": [pool.record_ids[int(i)] for i in indices],
            "parent": parent,
            "inherited_adam_age": cfg["inherited_updates"],
            "sampler_start": "Exact parent recovery order/offset/RNG restored by train_more",
            "auxiliary_gradient_preflight": auxiliary_probe(p, c, batch, objective),
            "test_id_evaluated": False,
        }
        write_json(args.output / "initial-verification.json", initial)
        standard = GradientProbe(batch)

        def diagnostic(step, p, c):
            row = standard(step, p, c)
            row["cycle_probe"] = auxiliary_probe(p, c, batch, objective)
            row["last_training_batch_components"] = None if objective is None else objective.last
            return row

        settings = {
            "additional_updates": cfg["additional_updates"],
            "seed": 0,
            "save_interval": cfg["save_interval"],
            "diagnostic_interval": cfg["diagnostic_interval"],
            "optimiser_initialisation": "Exact inherited Adam moments and age; new declared LR schedule",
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
            saved["training"]["costs"],
            diagnostic_callback=diagnostic,
            recovery=recovery,
            loss_function=objective,
        )
        if objective is not None:
            assert objective.completed == cfg["additional_updates"]
            write_json(args.output / "cycle-batch-history.json", objective.history)
        status(args.output, "end_only_validation")
        report = validate(p, c, data["val_id"], args.output, args.device)
        report.update(
            costs=costs,
            selected_update=cfg["joint_updates"],
            selection=cfg["selection"],
            cycle_mode=args.mode,
            cycle_weight=cfg["cycle_weight"],
            passed=report["identity"]["exact_accuracy"] >= cfg["competence_gate"]
            and report["identity"]["exact_accuracy"] - report["no_code"]["exact_accuracy"]
            >= cfg["code_gap_gate"],
        )
        assert all(digest(ROOT / k) == v for k, v in binding["sources"].items())
        assert digest(Path(cfg["predecessor_checkpoint"])) == parent["checkpoint_sha256"]
        assert digest(Path(cfg["predecessor_recovery"])) == parent["recovery_sha256"]
        checkpoint(args.output / "checkpoint.pt", p, c, cfg, "learned", report, binding)
        write_json(args.output / "training.json", report)
        status(
            args.output,
            "complete",
            total_updates=cfg["joint_updates"],
            run_seconds=time.perf_counter() - started,
            passed=report["passed"],
        )
    except BaseException:
        status(args.output, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
