"""Auditable five-stage selection experiment; each invocation owns a fresh directory."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from language_regularisation.analysis.figures import save_figure
from language_regularisation.analysis.interventions import (
    WholeProgramRecoder,
    code_statistics,
    remove_code,
    rename_symbols,
    swap_slots,
)
from language_regularisation.analysis.statistics import paired_hierarchical_interval
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.acquisition import acquire, evaluate, fresh_consumer
from language_regularisation.training.core import TrainConfig
from language_regularisation.training.meta import meta_objective
from language_regularisation.training.regimes import acquisition_training, ordinary_training

from .data import digest, generate, load
from .model import SelectionAdapter, SelectionConsumer, SelectionProducer

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("joint", "persistent", "reset", "acquisition", "continuous")


def sources():
    paths = list((ROOT / "experiments/object_selection").glob("*.py"))
    paths += list((ROOT / "src/language_regularisation").rglob("*.py"))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def request(output, config, dataset, purpose):
    output.mkdir(parents=True, exist_ok=False)
    binding = {
        "experiment": config["experiment"],
        "purpose": purpose,
        "config": config,
        "dataset_complete_sha256": digest(Path(dataset) / "complete.json"),
        "sources": sources(),
        "pid": os.getpid(),
        "created_unix": time.time(),
    }
    write_json(output / "request.json", binding)
    write_json(output / "config.json", config)
    for relative in binding["sources"]:
        destination = output / "sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    return binding


def status(output, stage, **fields):
    write_json(
        output / "status.json", {"stage": stage, "pid": os.getpid(), "time": time.time(), **fields}
    )


def config_train(cfg, device, updates, *, checkpoints=None, batch=None):
    return TrainConfig(
        updates=updates,
        batch_size=batch or cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        gradient_clip=1,
        checkpoints=tuple(checkpoints or [updates]),
        query_batch_size=128,
        device=device,
    )


def factory(condition, cfg):
    return lambda: SelectionConsumer(condition, cfg["slots"], cfg["alphabet"])


def producer(condition, cfg, seed, device):
    return fresh_consumer(
        lambda: SelectionProducer(
            condition,
            cfg["slots"],
            cfg["alphabet"],
            estimator=cfg.get("estimator", "softmax") if condition == "learned" else "softmax",
            score_normalisation=cfg.get("score_normalisation") if condition == "learned" else None,
            score_scale=cfg.get("score_scale", 1.0) if condition == "learned" else 1.0,
        ),
        seed_for("selection-producer", seed),
        device,
    )


def checkpoint(path, p, c, cfg, condition, training, binding):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "producer": p.state_dict(),
            "consumer": c.state_dict() if c else None,
            "producer_hash": module_hash(p),
            "consumer_hash": module_hash(c) if c else None,
            "config": cfg,
            "condition": condition,
            "training": training,
            "binding": binding,
        },
        tmp,
    )
    tmp.replace(path)


def joint(output, cfg, data, condition, seed, device, binding):
    output.mkdir()
    p = producer(condition, cfg, seed, device)
    make = factory(condition, cfg)
    c = fresh_consumer(make, seed_for("selection-resident", seed), device)
    adapter = SelectionAdapter(condition)
    tc = config_train(cfg, device, cfg["joint_updates"])

    def progress(step, loss):
        if step % 100 == 0:
            status(output, "stage1_training", update=step, total=tc.updates, loss=float(loss))

    c, result = ordinary_training(
        p,
        c,
        make,
        adapter,
        data["train_fit"],
        data["train_outer_query"],
        data["val_id"],
        tc,
        seed=seed,
        selection_interval=tc.updates,
        progress_callback=progress,
    )
    identity = evaluate(p, c, adapter, data["val_id"], 128, device)
    no_code = evaluate(p, c, SelectionAdapter(condition, remove_code), data["val_id"], 128, device)
    result.update(
        identity=identity,
        no_code=no_code,
        passed=identity["exact_accuracy"] >= cfg["competence_gate"]
        and identity["exact_accuracy"] - no_code["exact_accuracy"] >= cfg["code_gap_gate"],
    )
    checkpoint(output / "checkpoint.pt", p, c, cfg, condition, result, binding)
    write_json(output / "training.json", result)
    status(output, "stage1_complete", passed=result["passed"])
    return p, c, result


def acquisition_curves(output, cfg, p, condition, data, seeds, seed, device, *, final=False):
    output.mkdir()
    tc = config_train(
        cfg, device, cfg["acquisition_updates"], checkpoints=cfg["acquisition_checkpoints"]
    )
    results = []
    query_sets = [data["test_id"], data["test_ood"]] if final else [data["val_id"]]
    query_ids = tuple(i for records in query_sets for i in records.record_ids)
    write_json(
        output / "evaluation-records.json",
        {
            "record_ids": query_ids,
            "partitions": [records.partition for records in query_sets],
            "counts": [len(records) for records in query_sets],
        },
    )

    class RecordingAdapter(SelectionAdapter):
        def __init__(self):
            super().__init__(condition)
            self.predictions, self.targets = [], []

        def metrics(self, prediction, batch):
            self.predictions.append(prediction.argmax(-1).detach().cpu().numpy())
            self.targets.append(batch["target"].detach().cpu().numpy())
            return super().metrics(prediction, batch)

    for consumer_seed in seeds:
        adapter = RecordingAdapter()

        def retain_trials(step, _producer, _consumer, adapter=adapter, consumer_seed=consumer_seed):
            predictions = np.concatenate(adapter.predictions)
            targets = np.concatenate(adapter.targets)
            if len(predictions) != len(query_ids):
                raise RuntimeError("Incomplete acquisition trial coverage")
            np.savez_compressed(
                output / f"consumer-{consumer_seed}-step-{step}.npz",
                predicted=predictions,
                target=targets,
                correct=predictions == targets,
            )
            adapter.predictions.clear()
            adapter.targets.clear()
            return {"retained_trials": len(predictions)}

        actual_seed = seed_for("selection-evaluation-consumer", seed, consumer_seed)
        result = acquire(
            p,
            factory(condition, cfg),
            adapter,
            data["train_fit"],
            data["test_id" if final else "val_id"],
            tc,
            seed=actual_seed,
            extra_queries={"ood": data["test_ood"]} if final else None,
            checkpoint_evaluator=retain_trials,
        )
        row = {
            "generator_seed": seed,
            "consumer_seed": consumer_seed,
            "actual_consumer_seed": actual_seed,
            "producer_hash": result.producer_hash,
            "curve": result.curve,
            "costs": result.costs,
        }
        write_json(output / f"consumer-{consumer_seed}.json", row)
        # Save final fresh consumers to support intervention analysis without inheritance.
        if final:
            torch.save(
                {"consumer": result.consumer.state_dict(), "producer_hash": result.producer_hash},
                output / f"consumer-{consumer_seed}.pt",
            )
        results.append(row)
        status(
            output,
            "final_acquisition" if final else "development_acquisition",
            completed=len(results),
            total=len(seeds),
        )
    return results


def continuation(output, cfg, p0, c0, data, seed, device, binding, regime):
    output.mkdir()
    p = copy.deepcopy(p0)
    make = factory("learned", cfg)
    c = (
        copy.deepcopy(c0)
        if regime == "joint"
        else fresh_consumer(make, seed_for("selection-reset-initial", seed), device)
    )
    tc = config_train(cfg, device, cfg["continuation_updates"])
    probe = data["val_id"].batch(slice(0, 224), device)

    def progress(step, loss):
        if step % 100 == 0:
            status(output, "stage3_training", update=step, total=tc.updates, loss=float(loss))

    def snapshot(step, model):
        records = []
        for learner in (3000, 3001):
            diagnostic = acquire(
                model,
                make,
                SelectionAdapter(),
                data["train_fit"],
                data["val_id"],
                config_train(cfg, device, 512, checkpoints=[32, 128, 512]),
                seed=seed_for("selection-snapshot", seed, step, learner),
            )
            records.append(
                {"learner": learner, "curve": diagnostic.curve, "costs": diagnostic.costs}
            )
        return {
            "learners": records,
            "costs": {
                "flops": sum(r["costs"]["flops"] for r in records),
                "elapsed_seconds": sum(r["costs"]["elapsed_seconds"] for r in records),
            },
            "use": "diagnostic only, not checkpoint selection",
        }

    c, result = ordinary_training(
        p,
        c,
        make,
        SelectionAdapter(),
        data["train_fit"],
        data["train_outer_query"],
        data["val_id"],
        tc,
        regime=regime,
        seed=seed,
        reset_period=cfg["reset_period"],
        selection_interval=cfg["reset_period"] if regime == "reset" else tc.updates,
        probe=probe,
        probe_task_ids=data["val_id"].task_ids[:224],
        progress_callback=progress,
        snapshot_interval=4096,
        snapshot_callback=snapshot,
    )
    result["inherited_producer_hash"] = module_hash(p0)
    result["inherited_joint_costs"] = binding.get("joint_costs")
    checkpoint(output / "checkpoint.pt", p, c, cfg, "learned", result, binding)
    write_json(output / "training.json", result)
    return p, c


def explicit(output, cfg, p0, data, seed, device, binding):
    output.mkdir()
    p = copy.deepcopy(p0)
    tc = config_train(
        cfg,
        device,
        cfg["meta_updates"],
        checkpoints=cfg["meta_checkpoints"],
        batch=cfg["meta_batch_size"],
    )

    def progress(iteration, model, record):
        # Durable checkpoints are diagnostic snapshots, not resumable optimiser states.
        write_json(output / f"iteration-{iteration:04d}.json", record)
        status(
            output,
            "stage4_training",
            iteration=iteration + 1,
            total=cfg["meta_iterations"],
            outer_loss=record["outer_loss"],
        )
        if (iteration + 1) % 8 == 0:
            checkpoint(
                output / "latest.pt",
                model,
                None,
                cfg,
                "learned",
                {"iteration": iteration + 1, "resumable": False},
                binding,
            )

    logs = acquisition_training(
        p,
        factory("learned", cfg),
        SelectionAdapter(),
        data["train_fit"],
        data["train_outer_query"],
        tc,
        iterations=cfg["meta_iterations"],
        learners=cfg["meta_learners"],
        seed=seed,
        producer_lr=cfg["producer_lr"],
        callback=progress,
        outer_query_records=cfg["meta_query_records"],
    )
    result = {
        "logs": logs,
        "selection": "predeclared final iteration",
        "inherited_producer_hash": module_hash(p0),
        "inherited_joint_costs": binding.get("joint_costs"),
    }
    checkpoint(output / "checkpoint.pt", p, None, cfg, "learned", result, binding)
    write_json(output / "training.json", result)
    return p


def development_analysis(output, cfg, p, c, data, device):
    adapter = SelectionAdapter()
    metrics = {}
    transforms = {
        "identity": None,
        "no_code": remove_code,
        "slot_swap": lambda z: swap_slots(z, 0, 1),
        "rename_unadapted": lambda z: rename_symbols(z, [1, 2, 3, 0]),
    }
    for name, transform in transforms.items():
        metrics[name] = evaluate(
            p, c, SelectionAdapter(transform=transform), data["val_id"], 128, device
        )
    p.eval()
    with torch.no_grad():
        codes = [
            adapter.produce(p, data["val_id"].batch(slice(i, i + 128), device))
            for i in range(0, len(data["val_id"]), 128)
        ]
        z = Program(torch.cat([x.values for x in codes]), torch.cat([x.mask for x in codes]))
        fitcodes = [
            adapter.produce(p, data["train_fit"].batch(slice(i, i + 128), device))
            for i in range(0, len(data["train_fit"]), 128)
        ]
        fitz = Program(
            torch.cat([x.values for x in fitcodes]), torch.cat([x.mask for x in fitcodes])
        )
        recoder = WholeProgramRecoder(fitz, seed=231027)
        metrics["finite_fit_catalogue_coverage"] = float(np.mean(recoder.covers(z)))
        if all(recoder.covers(z)):
            metrics["whole_code_unadapted"] = evaluate(
                p, c, SelectionAdapter(transform=recoder), data["val_id"], 128, device
            )
        # Probes learn mappings on train_fit only; evaluator factors never train the producer.
        x = fitz.values.flatten(1).cpu().numpy()
        vx = z.values.flatten(1).cpu().numpy()
        x = np.column_stack([x, np.ones(len(x))])
        vx = np.column_stack([vx, np.ones(len(vx))])
        factors = np.array([r["factors"] for r in data["train_fit"].rows])
        expected = np.array([r["factors"] for r in data["val_id"].rows])
        metrics["fit_only_ridge_factor_probe"] = []
        for axis in range(3):
            y = np.eye(4)[factors[:, axis]]
            weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
            metrics["fit_only_ridge_factor_probe"].append(
                float(((vx @ weights).argmax(-1) == expected[:, axis]).mean())
            )
        metrics["code_statistics"] = code_statistics(z)
        metrics["development_codes"] = z.ids.cpu().tolist()
        metrics["development_tasks"] = list(data["val_id"].task_ids)
    write_json(output, metrics)


def worker(args, cfg):
    output = Path(args.output)
    started = time.perf_counter()
    binding = request(output, cfg, args.dataset, args.mode)
    data = load(args.dataset, args.device)
    try:
        if args.mode == "pilot":
            results = {}
            for condition in ("oracle", "direct", "learned", "continuous"):
                status(output, "stage1_pilot", condition=condition)
                p, c, report = joint(
                    output / condition, cfg, data, condition, 0, args.device, binding
                )
                results[condition] = report["passed"]
                if condition == "learned":
                    development_analysis(
                        output / "learned-analysis.json", cfg, p, c, data, args.device
                    )
                write_json(output / "gates.json", results)
                if not report["passed"]:
                    status(output, "stopped_bad_result", condition=condition, gates=results)
                    return
            # Full declared exact unroll, independent learners: resource check only.
            status(output, "exact_meta_preflight")
            tc = config_train(
                cfg,
                args.device,
                cfg["meta_updates"],
                checkpoints=cfg["meta_checkpoints"],
                batch=cfg["meta_batch_size"],
            )
            torch.cuda.reset_peak_memory_stats() if args.device.startswith("cuda") else None
            lp = producer("learned", cfg, 99, args.device)
            loss, record = meta_objective(
                lp,
                factory("learned", cfg),
                SelectionAdapter(),
                data["train_fit"],
                data["train_outer_query"].subset(range(cfg["meta_query_records"])),
                tc,
                seeds=tuple(
                    seed_for("selection-preflight", i) for i in range(cfg["meta_learners"])
                ),
                backward=True,
            )
            gradients = [p.grad for p in lp.parameters() if p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                raise RuntimeError("Invalid exact meta gradients")
            record.update(
                loss=float(loss),
                peak_cuda_bytes=torch.cuda.max_memory_allocated()
                if args.device.startswith("cuda")
                else None,
            )
            write_json(output / "exact-meta-preflight.json", record)
            status(output, "pilot_passed", gates=results)
            return
        seed = args.seed
        status(output, "stage1_joint")
        p, c, report = joint(output / "joint", cfg, data, "learned", seed, args.device, binding)
        binding["joint_costs"] = report["costs"]
        # Retain and evaluate every generator, including any seed failing competence.
        status(output, "stage2_fresh_acquisition", joint_gate=report["passed"])
        acquisition_curves(
            output / "stage2",
            cfg,
            p,
            "learned",
            data,
            cfg["development_consumer_seeds"],
            seed,
            args.device,
        )
        status(output, "stage3_persistent")
        pp, pc = continuation(
            output / "persistent", cfg, p, c, data, seed, args.device, binding, "joint"
        )
        status(output, "stage3_reset")
        rp, rc = continuation(
            output / "reset", cfg, p, c, data, seed, args.device, binding, "reset"
        )
        status(output, "stage4_explicit")
        ap = explicit(output / "acquisition", cfg, p, data, seed, args.device, binding)
        status(output, "stage5_continuous_control")
        cp, cc, _ = joint(
            output / "continuous", cfg, data, "continuous", seed, args.device, binding
        )
        models = {
            "joint": (p, c),
            "persistent": (pp, pc),
            "reset": (rp, rc),
            "acquisition": (ap, None),
            "continuous": (cp, cc),
        }
        for name, (model, consumer) in models.items():
            if consumer is not None and name != "continuous":
                development_analysis(
                    output / f"{name}-development-analysis.json",
                    cfg,
                    model,
                    consumer,
                    data,
                    args.device,
                )
        # Only now open final partitions; final outcomes never select weights or budgets.
        final = load(args.dataset, args.device, final=True)
        for name, (model, _) in models.items():
            status(output, "stage5_final_acquisition", method=name)
            acquisition_curves(
                output / f"final-{name}",
                cfg,
                model,
                "continuous" if name == "continuous" else "learned",
                final,
                cfg["consumer_seeds"],
                seed,
                args.device,
                final=True,
            )
        status(
            output,
            "all_five_stages_complete",
            joint_gate=report["passed"],
            total_worker_wall_seconds=time.perf_counter() - started,
        )
    except BaseException as exc:
        status(output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc())
        raise


def analyse(output, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    values = {}
    for method in METHODS:
        values[method] = {}
        for seed in cfg["generator_seeds"]:
            values[method][seed] = {}
            for consumer in cfg["consumer_seeds"]:
                path = (
                    output / f"generator-{seed}" / f"final-{method}" / f"consumer-{consumer}.json"
                )
                record = json.loads(path.read_text())  # Missing runs are an error, never dropped.
                values[method][seed][consumer] = record["curve"]
                for point in record["curve"]:
                    rows.append(
                        {"method": method, "generator": seed, "consumer": consumer, **point}
                    )
    comparisons = {}
    for metric in ("exact_accuracy", "ood_exact_accuracy"):
        for baseline in ("persistent", "reset"):
            for step in (32, cfg["acquisition_updates"]):

                def at(method, metric=metric, step=step):
                    return {
                        g: {
                            c: next(r[metric] for r in curve if r["updates"] == step)
                            for c, curve in learners.items()
                        }
                        for g, learners in values[method].items()
                    }

                comparisons[f"acquisition-minus-{baseline}/{metric}/{step}"] = (
                    paired_hierarchical_interval(at("acquisition"), at(baseline), seed=231028)
                )
    write_json(output / "comparisons.json", comparisons)
    fig, ax = plt.subplots()
    for method in METHODS:
        y = [
            np.mean(
                [
                    r["exact_accuracy"]
                    for r in rows
                    if r["method"] == method and r["updates"] == step
                ]
            )
            for step in cfg["acquisition_checkpoints"]
        ]
        ax.plot(cfg["acquisition_checkpoints"], y, marker="o", label=method)
    ax.set(xlabel="Fresh consumer updates", ylabel="Final ID selection accuracy", ylim=(0, 1))
    ax.set_xscale("symlog", linthresh=1)
    ax.legend()
    save_figure(
        fig,
        output / "acquisition-curves",
        title="Object selection: independent consumers",
        data=rows,
        close=True,
    )
    write_json(
        output / "interpretation.json",
        {
            "replication": "five generators, ten paired fresh consumers per method",
            "causal_limit": "Equal added consumer updates do not imply equal total compute; exact meta backward costs differ.",
            "claims": "Intervals describe this selection dataset only; no physical competence or syntax claim.",
            "all_five_stages_executed": True,
        },
    )


def campaign(args, cfg):
    output = Path(args.output)
    binding = request(output, cfg, args.dataset, "five-stage-campaign")

    def launch(mode, directory, device, seed=0):
        if sources() != binding["sources"]:
            raise RuntimeError("Frozen experiment source changed")
        command = [
            sys.executable,
            "-m",
            "experiments.object_selection.run",
            mode,
            "--dataset",
            str(Path(args.dataset).resolve()),
            "--config",
            str((output / "config.json").resolve()),
            "--output",
            str(directory),
            "--device",
            device,
            "--seed",
            str(seed),
        ]
        with directory.with_suffix(".log").open("w") as stream:
            return subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)

    try:
        pilot = launch("pilot", output / "pilot", "cuda:0")
        status(output, "pilot", child_pid=pilot.pid)
        if pilot.wait() != 0:
            raise RuntimeError("Pilot failed; retained diagnostics")
        ps = json.loads((output / "pilot/status.json").read_text())
        if ps["stage"] != "pilot_passed":
            status(output, "stopped_bad_result", pilot=ps)
            return
        pending = list(cfg["generator_seeds"])
        active = {}
        while pending or active:
            for device in ("cuda:0", "cuda:1"):
                if device not in active and pending:
                    seed = pending.pop(0)
                    active[device] = (
                        seed,
                        launch("generator", output / f"generator-{seed}", device, seed),
                    )
            status(
                output,
                "five_stages",
                active={d: {"seed": s, "pid": p.pid} for d, (s, p) in active.items()},
                pending=pending,
            )
            time.sleep(10)
            for device, (seed, process) in list(active.items()):
                if process.poll() is not None:
                    if process.returncode != 0:
                        raise RuntimeError(f"Generator {seed} failed; all records retained")
                    del active[device]
        analyse(output, cfg)
        status(output, "complete")
    except BaseException as exc:
        status(output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("mode", choices=("generate", "pilot", "generator", "campaign", "analyse"))
    parser.add_argument("--dataset")
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/object_selection/v1.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    torch.set_num_threads(1)
    if args.mode == "generate":
        generate(args.output, workers=args.workers, seed=cfg["seed"])
    elif args.mode == "campaign":
        campaign(args, cfg)
    elif args.mode == "analyse":
        analyse(Path(args.output), cfg)
    else:
        worker(args, cfg)


if __name__ == "__main__":
    main()
