"""Three shared continuous prefixes, each forked into matched long-training arms."""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from experiments.object_selection.continue_training import update_learning_rate
from experiments.object_selection.continuous_annealing import annealing_state, messages
from experiments.object_selection.data import digest, load
from experiments.object_selection.run import (
    ROOT,
    checkpoint,
    factory,
    producer,
    request,
    sources,
    status,
)
from language_regularisation.analysis.interventions import remove_code
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.acquisition import fresh_consumer
from language_regularisation.training.core import BatchSchedule, concatenate_records


def read(path):
    return json.loads(Path(path).read_text())


def measure(p, c, records, state, path):
    device = str(next(p.parameters()).device)
    arrays = {
        "target": [],
        "native_predicted": [],
        "native_loss": [],
        "hard_predicted": [],
        "hard_loss": [],
        "no_code_predicted": [],
        "no_code_loss": [],
        "hard_codes": [],
    }
    hard_state = dict(state, mix=1.0, hard=True)
    p.eval()
    c.eval()
    with torch.inference_mode():
        for start in range(0, len(records), 128):
            batch = records.batch(slice(start, start + 128), device)
            raw = p(batch["goal"]).values
            from experiments.object_selection.continuous_annealing import transform_raw

            z = transform_raw(raw, state)
            hard_z = transform_raw(raw, hard_state)
            arrays["target"].extend(batch["target"].cpu().tolist())
            arrays["hard_codes"].extend(hard_z.ids.cpu().tolist())
            for label, program in [("native", z), ("hard", hard_z), ("no_code", remove_code(z))]:
                scores = c(batch["candidates"], program)
                if not torch.isfinite(scores).all():
                    raise FloatingPointError("Non-finite evaluation scores")
                arrays[label + "_predicted"].extend(scores.argmax(-1).cpu().tolist())
                arrays[label + "_loss"].extend(
                    F.cross_entropy(scores, batch["target"], reduction="none").cpu().tolist()
                )
    arrays = {k: np.array(v) for k, v in arrays.items()}
    assert np.array_equal(arrays["target"], [r["target"] for r in records.rows])
    result = {}
    for label in ["native", "hard", "no_code"]:
        good = arrays[label + "_predicted"] == arrays["target"]
        arrays[label + "_correct"] = good
        result[label] = {
            "correct": int(good.sum()),
            "records": len(records),
            "accuracy": float(good.mean()),
            "cross_entropy": float(arrays[label + "_loss"].mean()),
        }
    np.savez_compressed(path, **arrays)
    result["trials_sha256"] = digest(path)
    return result


def worker(original, output, mode, seed, device, parent, smoke):
    torch.set_num_threads(1)
    cfg = copy.deepcopy(original)
    cfg.update(seed=seed, arm=mode)
    if smoke:
        cfg.update(joint_updates=10, evaluation_interval=2)
        cfg["lr_schedule"]["warmup_updates"] = 2
        cfg["annealing"].update(start_update=4, end_update=8)
    total = cfg["joint_updates"]
    boundary = cfg["annealing"]["start_update"]
    annealing_state(cfg["annealing"], 0, total, "annealed")
    if (mode == "prefix") != (parent is None):
        raise ValueError("Arms require their own shared prefix")
    dataset = Path(cfg["dataset"])
    assert digest(dataset / "complete.json") == cfg["dataset_complete_sha256"]
    binding = request(
        output,
        cfg,
        dataset,
        "Continuous prefix and exact-state paired annealing; final endpoint primary",
    )
    relative = str(Path(__file__).relative_to(ROOT))
    binding["sources"][relative] = digest(__file__)
    (output / "sources" / relative).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, output / "sources" / relative)
    write_json(output / "request.json", binding)
    started = time.perf_counter()
    try:
        data = load(dataset, device, final=True)
        pool = concatenate_records(
            data["train_fit"], data["train_outer_query"], partition="train_fit"
        )
        pool.assert_inner()
        p = producer("continuous", cfg, seed, device)
        c = fresh_consumer(factory("continuous", cfg), seed_for("selection-resident", seed), device)
        parameters = list(p.parameters()) + list(c.parameters())
        initial = {
            "producer_hash": module_hash(p),
            "consumer_hash": module_hash(c),
            "order_seed": seed_for("task-order", seed),
            "seed": seed,
        }
        optimiser = torch.optim.Adam(parameters, lr=cfg["learning_rate"])
        sampler = BatchSchedule(len(pool), cfg["batch_size"], initial["order_seed"])
        start = 0
        parent_sha = None
        if parent is not None:
            parent_sha = digest(parent / "recovery.pt")
            saved = torch.load(parent / "recovery.pt", map_location="cpu", weights_only=False)
            assert read(parent / "status.json")["stage"] == "complete"
            assert saved["update"] == boundary and saved["config"]["seed"] == seed
            comparable = {k: v for k, v in cfg.items() if k != "arm"}
            assert {k: v for k, v in saved["config"].items() if k != "arm"} == comparable
            assert saved["initial"] == initial
            assert saved["binding"]["sources"] == binding["sources"]
            for label, model in [("producer", p), ("consumer", c)]:
                model.load_state_dict(saved[label])
            optimiser.load_state_dict(saved["optimiser"])
            sampler.order = saved["schedule"]["order"].cpu()
            sampler.offset = saved["schedule"]["offset"]
            sampler.rng.set_state(saved["schedule"]["rng"].cpu())
            torch.set_rng_state(saved["torch_rng"].cpu())
            torch.cuda.set_rng_state(saved["device_rng"].cpu(), device)
            start = saved["update"]
            assert {int(v["step"]) for v in optimiser.state.values()} == {boundary}
        write_json(
            output / "initial-verification.json",
            {
                "random_initial": initial,
                "starting_producer_hash": module_hash(p),
                "starting_consumer_hash": module_hash(c),
                "starting_adam_age": start,
                "inherited_updates": start,
                "parent_recovery_sha256": parent_sha,
            },
        )
        curve = []
        history = []
        best = None
        used_mode = "continuous" if mode == "prefix" else mode

        def observe(age):
            nonlocal best
            before = (module_hash(p), module_hash(c))
            cpu_rng = torch.get_rng_state().clone()
            gpu_rng = torch.cuda.get_rng_state(device).clone()
            state = annealing_state(cfg["annealing"], age, total, used_mode)
            row = {"update": age, "channel": state}
            optimiser.zero_grad(set_to_none=True)
            for split in ["val_id", "test_ood"]:
                write_json(output / f"{split}-record-ids.json", list(data[split].record_ids))
                row[split] = measure(p, c, data[split], state, output / f"step-{age}-{split}.npz")
            assert before == (module_hash(p), module_hash(c))
            assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(
                gpu_rng, torch.cuda.get_rng_state(device)
            )
            curve.append(row)
            write_json(output / "curve.json", curve)
            # Rank only by actual deployment channel: hard for annealed, raw for continuous.
            label = "hard" if mode == "annealed" else "native"
            if (
                best is None
                or row["test_ood"][label]["correct"] > best["test_ood"][label]["correct"]
            ):
                best = copy.deepcopy(row)
                checkpoint(
                    output / "best-development.pt",
                    p,
                    c,
                    cfg,
                    "learned" if mode == "annealed" else "continuous",
                    {
                        "selected_update": age,
                        "evaluation_channel": label,
                        "selection": "Exposed OOD development",
                    },
                    binding,
                )
                write_json(output / "best.json", best)
            status(
                output,
                "training",
                update=age,
                total=total,
                mode=mode,
                channel=state,
                native_ood=row["test_ood"]["native"]["accuracy"],
                hard_ood=row["test_ood"]["hard"]["accuracy"],
            )

        observe(start)
        end = boundary if mode == "prefix" else total
        with FlopCounterMode(display=False) as counter:
            for step in range(start + 1, end + 1):
                state = annealing_state(cfg["annealing"], step, total, used_mode)
                p.train()
                c.train()
                for group in optimiser.param_groups:
                    group["lr"] = update_learning_rate(cfg, step, total)
                ix = sampler.next()
                batch = pool.batch(ix, device)
                optimiser.zero_grad(set_to_none=True)
                z = messages(p, batch["goal"], state)
                loss = F.cross_entropy(c(batch["candidates"], z), batch["target"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite task loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
                optimiser.step()
                history.append(
                    {
                        "update": step,
                        **state,
                        "lr": optimiser.param_groups[0]["lr"],
                        "task_loss": float(loss.detach()),
                        "preclip_gradient_l2": float(norm),
                    }
                )
                if step % cfg["evaluation_interval"] == 0 or step in [
                    boundary,
                    cfg["annealing"]["end_update"],
                    end,
                ]:
                    record = {
                        "producer": p.state_dict(),
                        "consumer": c.state_dict(),
                        "optimiser": optimiser.state_dict(),
                        "update": step,
                        "config": cfg,
                        "binding": binding,
                        "initial": initial,
                        "schedule": {
                            "order": sampler.order,
                            "offset": sampler.offset,
                            "rng": sampler.rng.get_state(),
                        },
                        "torch_rng": torch.get_rng_state(),
                        "device_rng": torch.cuda.get_rng_state(device),
                        "parent_recovery_sha256": parent_sha,
                        "starting_update": start,
                        "resume_supported": False,
                    }
                    torch.save(record, output / "recovery.tmp")
                    (output / "recovery.tmp").replace(output / "recovery.pt")
                    write_json(output / "training-history.json", history)
                    observe(step)
        saved = torch.load(output / "recovery.pt", map_location="cpu", weights_only=False)
        assert saved["update"] == end and {
            int(v["step"]) for v in saved["optimiser"]["state"].values()
        } == {end}
        replay = BatchSchedule(len(pool), cfg["batch_size"], initial["order_seed"])
        for _ in range(end):
            replay.next()
        assert replay.offset == saved["schedule"]["offset"] and torch.equal(
            replay.order, saved["schedule"]["order"]
        )
        assert torch.equal(replay.rng.get_state(), saved["schedule"]["rng"])
        for row in history:
            wanted = annealing_state(cfg["annealing"], row["update"], total, used_mode)
            assert all(row[k] == v for k, v in wanted.items())
        assert all(
            digest(ROOT / n) == digest(output / "sources" / n) == h
            for n, h in binding["sources"].items()
        )
        assert digest(dataset / "complete.json") == binding["dataset_complete_sha256"]
        if parent is not None:
            assert digest(parent / "recovery.pt") == parent_sha
        label = "hard" if mode == "annealed" else "native"
        report = {
            "mode": mode,
            "seed": seed,
            "total_updates": end,
            "inherited_updates": start,
            "new_updates": end - start,
            "new_record_visits": (end - start) * cfg["batch_size"],
            "final_id": curve[-1]["val_id"][label],
            "final_ood": curve[-1]["test_ood"][label],
            "final_all_channels": curve[-1],
            "best_update": best["update"],
            "best_id": best["val_id"][label],
            "best_ood": best["test_ood"][label],
            "evaluation_channel": label,
            "seconds": time.perf_counter() - started,
            "supported_flops_including_inloop_evaluation": int(counter.get_total_flops()),
            "test_id_evaluated": False,
            "parameter_count": sum(t.numel() for t in parameters),
        }
        checkpoint(
            output / "checkpoint.pt",
            p,
            c,
            cfg,
            "learned" if mode == "annealed" else "continuous",
            {"selected_update": end, **report},
            binding,
        )
        for kind, file, expected in [
            ("final", "checkpoint.pt", curve[-1]),
            ("best", "best-development.pt", best),
        ]:
            ck = torch.load(output / file, map_location=device, weights_only=False)
            p.load_state_dict(ck["producer"])
            c.load_state_dict(ck["consumer"])
            for split in ["val_id", "test_ood"]:
                actual = measure(
                    p, c, data[split], expected["channel"], output / f"verify-{kind}-{split}.npz"
                )
                assert all(actual[k] == expected[split][k] for k in ["native", "hard", "no_code"])
                old = np.load(output / f"step-{expected['update']}-{split}.npz")
                now = np.load(output / f"verify-{kind}-{split}.npz")
                assert all(np.array_equal(old[k], now[k]) for k in old.files)
        report["all_terminal_audits_passed"] = True
        write_json(output / "summary.json", report)
        status(output, "complete", **report)
    except BaseException:
        status(output, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


def campaign(args):
    cfg = read(args.config)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    binding = sources() | {str(Path(__file__).relative_to(ROOT)): digest(__file__)}
    config_sha = digest(args.config)
    write_json(
        root / "request.json",
        {"config": cfg, "sources": binding, "pid": os.getpid(), "smoke": args.smoke},
    )
    started = time.perf_counter()
    results = []
    seeds = [0] if args.smoke else cfg["seeds"]

    def launch(mode, seed, gpu, parent=None):
        assert digest(args.config) == config_sha and all(
            digest(ROOT / n) == h for n, h in binding.items()
        )
        out = root / f"{mode}-seed{seed}"
        cmd = [
            sys.executable,
            "-m",
            "scripts.run_selection_continuous_annealing",
            "--config",
            str(args.config),
            "--output",
            str(out),
            "--mode",
            mode,
            "--seed",
            str(seed),
            "--device",
            f"cuda:{gpu}",
        ]
        if parent is not None:
            cmd += ["--parent", str(parent)]
        if args.smoke:
            cmd.append("--smoke")
        with (root / f"{mode}-seed{seed}.log").open("w") as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            write_json(root / f"{mode}-process.json", {"pid": child.pid, "command": cmd})
            if child.wait() != 0:
                raise RuntimeError(f"{mode} seed{seed} failed; partial evidence retained")
        return read(out / "summary.json")

    try:
        for seed in seeds:
            status(root, "prefix_training", seed=seed)
            results.append(launch("prefix", seed, 0))
            status(root, "paired_training", seed=seed)
            with ThreadPoolExecutor(max_workers=2) as ex:
                futures = [
                    ex.submit(launch, m, seed, g, root / f"prefix-seed{seed}")
                    for m, g in [("continuous", 0), ("annealed", 1)]
                ]
                results.extend(f.result() for f in futures)
            a = read(root / f"annealed-seed{seed}/initial-verification.json")
            b = read(root / f"continuous-seed{seed}/initial-verification.json")
            assert a == b
            write_json(root / "completed.json", results)
        aggregates = {}
        for mode in ["continuous", "annealed"]:
            selected = [r for r in results if r["mode"] == mode]
            aggregates[mode] = {}
            for metric in ["final_id", "final_ood", "best_ood"]:
                values = [r[metric]["accuracy"] for r in selected]
                aggregates[mode][metric] = {
                    "mean": float(np.mean(values)),
                    "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    "n": len(values),
                }
        report = {
            "runs": results,
            "aggregate": aggregates,
            "seconds": time.perf_counter() - started,
            "new_updates": sum(r["new_updates"] for r in results),
            "new_record_visits": sum(r["new_record_visits"] for r in results),
            "shared_prefix_counted_once": True,
            "test_id_evaluated": False,
        }
        write_json(root / "summary.json", report)
        status(root, "complete", seconds=report["seconds"])
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mode", choices=["prefix", "continuous", "annealed"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--parent", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.mode:
        worker(
            read(args.config),
            args.output,
            args.mode,
            args.seed,
            args.device,
            args.parent,
            args.smoke,
        )
    else:
        campaign(args)


if __name__ == "__main__":
    main()
