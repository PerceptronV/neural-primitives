"""Fresh paired grid3 soft-to-hard experiment; unchanged historical model defaults."""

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
from experiments.object_selection.contrastive_cycle import RampedContrastiveCycleObjective
from experiments.object_selection.cycle_experiment import fresh_models
from experiments.object_selection.data import digest, load
from experiments.object_selection.run import ROOT, checkpoint, request, sources, status
from experiments.object_selection.soft_to_hard import channel_schedule, training_messages
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.core import BatchSchedule, concatenate_records
from scripts.run_selection_grid3_discrete_grid import OODTracker, audit_training


def read(path):
    return json.loads(Path(path).read_text())


def soft_measure(p, c, records, temperature, path):
    arrays = {"target": [], "predicted": [], "loss": [], "max_probability": [], "entropy": []}
    device = str(next(p.parameters()).device)
    with torch.inference_mode():
        for start in range(0, len(records), 128):
            b = records.batch(slice(start, start + 128), device)
            z, _ = training_messages(p, b["goal"], temperature, False)
            scores = c(b["candidates"], z)
            arrays["target"].extend(b["target"].cpu().tolist())
            arrays["predicted"].extend(scores.argmax(-1).cpu().tolist())
            arrays["loss"].extend(
                F.cross_entropy(scores, b["target"], reduction="none").cpu().tolist()
            )
            arrays["max_probability"].extend(z.values.max(-1).values.mean(-1).cpu().tolist())
            entropy = -(z.values * z.values.clamp_min(1e-30).log()).sum(-1).mean(-1)
            arrays["entropy"].extend(entropy.cpu().tolist())
    arrays = {k: np.array(v) for k, v in arrays.items()}
    assert np.array_equal(arrays["target"], [r["target"] for r in records.rows])
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(path, **arrays)
    return {
        "correct": int((arrays["target"] == arrays["predicted"]).sum()),
        "records": len(records),
        "accuracy": float((arrays["target"] == arrays["predicted"]).mean()),
        "cross_entropy": float(arrays["loss"].mean()),
        "mean_max_probability": float(arrays["max_probability"].mean()),
        "mean_entropy_nats": float(arrays["entropy"].mean()),
        "trials_sha256": digest(path),
    }


def worker(cfg, output, mode, seed, device, smoke):
    torch.set_num_threads(1)
    cfg = copy.deepcopy(cfg)
    cfg.update(seed=seed, channel_mode=mode)
    if smoke:
        cfg.update(
            joint_updates=8,
            cycle_ramp_updates=8,
            save_interval=4,
            snapshot_interval=4,
            diagnostic_interval=4,
        )
        cfg["lr_schedule"]["warmup_updates"] = 2
        cfg["soft_to_hard"]["soft_updates"] = 6
    total = cfg["joint_updates"]
    channel_schedule(cfg["soft_to_hard"], 1, total, mode)
    dataset = Path(cfg["dataset"])
    assert digest(dataset / "complete.json") == cfg["dataset_complete_sha256"]
    binding = request(
        output, cfg, dataset, "Soft-to-hard paired development; hard fixed endpoint primary"
    )
    # Bind directly imported script helpers too, beyond the package source snapshot.
    for path in [
        Path(__file__).relative_to(ROOT),
        Path("scripts/run_selection_grid3_discrete_grid.py"),
        Path("scripts/run_selection_ood_curves.py"),
    ]:
        binding["sources"][str(path)] = digest(ROOT / path)
        (output / "sources" / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, output / "sources" / path)
    write_json(output / "request.json", binding)
    started = time.perf_counter()
    try:
        data = load(dataset, device, final=True)
        pool = concatenate_records(
            data["train_fit"], data["train_outer_query"], partition="train_fit"
        )
        pool.assert_inner()
        p, c = fresh_models(cfg, device)
        parameters = list(p.parameters()) + list(c.parameters())
        initial = {
            "producer_hash": module_hash(p),
            "consumer_hash": module_hash(c),
            "order_seed": seed_for("task-order", seed),
            "seed": seed,
            "inherited_updates": 0,
            "initial_adam_age": 0,
        }
        write_json(output / "initial-verification.json", initial)
        optimiser = torch.optim.Adam(parameters, lr=cfg["learning_rate"])
        sampler = BatchSchedule(len(pool), cfg["batch_size"], initial["order_seed"])
        objective = RampedContrastiveCycleObjective(
            cfg["cycle_weight"],
            cfg["contrastive_temperature"],
            p,
            c,
            cfg["cycle_gradient_clip_ratio"],
            total,
            cfg["cycle_initial_fraction"],
        )
        tracker = OODTracker(output, cfg, binding, data)
        soft_curve, schedule_rows = [], []

        def observe(age, snapshot_sha):
            # Evaluation sees full splits but returns no labels/metrics to the optimiser.
            before = (module_hash(p), module_hash(c))
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = torch.cuda.get_rng_state_all() if device.startswith("cuda") else []
            optimiser.zero_grad(set_to_none=True)
            tracker.observe(age, p, c, snapshot_sha)
            temp, _ = channel_schedule(cfg["soft_to_hard"], max(1, age), total, mode)
            row = {"updates": age, "temperature": temp}
            for split in ["val_id", "test_ood"]:
                row[split] = soft_measure(
                    p, c, data[split], temp, output / "tracking" / f"soft-step-{age}-{split}.npz"
                )
            soft_curve.append(row)
            write_json(output / "tracking/soft-curve.json", soft_curve)
            assert before == (module_hash(p), module_hash(c))
            assert torch.equal(cpu_rng, torch.get_rng_state())
            assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))

        observe(0, None)
        seen = set()
        with FlopCounterMode(display=False) as counter:
            for step in range(1, total + 1):
                p.train()
                c.train()
                temp, hard = channel_schedule(cfg["soft_to_hard"], step, total, mode)
                for group in optimiser.param_groups:
                    group["lr"] = update_learning_rate(cfg, step, total)
                ix = sampler.next()
                seen.update(pool.example_ids[int(i)] for i in ix)
                batch = pool.batch(ix, device)
                optimiser.zero_grad(set_to_none=True)
                z, target_z = training_messages(p, batch["goal"], temp, hard)
                prediction = c(batch["candidates"], z)
                loss = objective(p, target_z, prediction, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                objective.backward(loss)
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
                optimiser.step()
                schedule_rows.append(
                    {
                        "update": step,
                        "temperature": temp,
                        "hard_forward": hard,
                        "learning_rate": optimiser.param_groups[0]["lr"],
                        "loss": float(loss.detach()),
                        "global_preclip_gradient_l2": float(norm),
                    }
                )
                if step % cfg["save_interval"] == 0 or step == total:
                    state = {
                        "producer": p.state_dict(),
                        "consumer": c.state_dict(),
                        "optimiser": optimiser.state_dict(),
                        "additional_update": step,
                        "total_update": step,
                        "inherited_costs": {"updates": 0},
                        "model_config": cfg,
                        "binding": binding,
                        "schedule": {
                            "order": sampler.order,
                            "offset": sampler.offset,
                            "rng": sampler.rng.get_state(),
                        },
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all(),
                        "seen_examples": sorted(seen),
                        "channel": schedule_rows[-1],
                        "objective_completed": objective.completed,
                        "resume_supported": False,
                    }
                    temporary = output / "recovery.tmp"
                    torch.save(state, temporary)
                    temporary.replace(output / "recovery.pt")
                    write_json(output / "cycle-batch-history.json", objective.history)
                    write_json(output / "channel-history.json", schedule_rows)
                    observe(step, digest(output / "recovery.pt"))
                    status(
                        output,
                        "training",
                        update=step,
                        total=total,
                        mode=mode,
                        temperature=temp,
                        hard_forward=hard,
                    )
        saved = audit_training(output, cfg)
        assert saved["objective_completed"] == total
        replay = BatchSchedule(len(pool), cfg["batch_size"], initial["order_seed"])
        for _ in range(total):
            replay.next()
        assert torch.equal(replay.order, saved["schedule"]["order"])
        assert replay.offset == saved["schedule"]["offset"]
        assert torch.equal(replay.rng.get_state(), saved["schedule"]["rng"])
        for row in schedule_rows:
            temp, hard = channel_schedule(cfg["soft_to_hard"], row["update"], total, mode)
            assert temp == row["temperature"] and hard == row["hard_forward"]
        assert all(
            digest(ROOT / n) == digest(output / "sources" / n) == sha
            for n, sha in binding["sources"].items()
        )
        assert digest(dataset / "complete.json") == binding["dataset_complete_sha256"]
        latest = tracker.curve[-1]
        report = {
            "mode": mode,
            "seed": seed,
            "updates": total,
            "inherited_updates": 0,
            "final_id": latest["val_id"]["identity"],
            "final_ood": latest["test_ood"]["identity"],
            "best_update": tracker.best["updates"],
            "best_id": tracker.best["val_id"]["identity"],
            "best_ood": tracker.best["test_ood"]["identity"],
            "final_soft": soft_curve[-1],
            "seconds": time.perf_counter() - started,
            "record_visits": total * cfg["batch_size"],
            "supported_flops_including_evaluation": int(counter.get_total_flops()),
            "test_id_evaluated": False,
            "primary": "hard fixed endpoint",
            "best_is_ood_validation_selected": True,
            "all_schedule_gradient_sampler_audits_passed": True,
        }
        checkpoint(
            output / "checkpoint.pt",
            p,
            c,
            cfg,
            "learned",
            {"selected_update": total, **report},
            binding,
        )
        for label, path in [
            ("final", output / "checkpoint.pt"),
            ("best", output / "best-ood-accuracy.pt"),
        ]:
            ck = torch.load(path, map_location=device, weights_only=False)
            p.load_state_dict(ck["producer"])
            c.load_state_dict(ck["consumer"])
            from scripts.run_selection_ood_curves import measure

            expected = latest if label == "final" else tracker.best
            for split in ["val_id", "test_ood"]:
                actual = measure(p, c, data[split], output / f"verify-{label}-{split}.npz")
                assert actual["identity"] == expected[split]["identity"]
                original = np.load(output / "tracking" / f"step-{expected['updates']}-{split}.npz")
                check = np.load(output / f"verify-{label}-{split}.npz")
                assert all(np.array_equal(original[k], check[k]) for k in original.files)
        write_json(output / "summary.json", report)
        status(output, "complete", **report)
    except BaseException:
        status(output, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


def campaign(args):
    cfg = read(args.config)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, root / "config.json")
    write_json(
        root / "request.json",
        {"config": cfg, "pid": os.getpid(), "smoke": args.smoke, "source_sha256": digest(__file__)},
    )
    bound = sources() | {str(Path(__file__).relative_to(ROOT)): digest(__file__)}
    config_sha = digest(args.config)

    def verify_bound():
        assert digest(args.config) == config_sha
        assert all(digest(ROOT / n) == h for n, h in bound.items())

    write_json(root / "source-binding.json", bound)
    started = time.perf_counter()
    seeds = [0] if args.smoke else cfg["seeds"]

    def arm(mode, gpu):
        rows = []
        for seed in seeds:
            verify_bound()
            out = root / f"{mode}-seed{seed}"
            command = [
                sys.executable,
                "-m",
                "scripts.run_selection_soft_to_hard",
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
            if args.smoke:
                command.append("--smoke")
            with (root / f"{mode}-seed{seed}.log").open("w") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                write_json(root / f"{mode}-process.json", {"pid": child.pid, "command": command})
                if child.wait() != 0:
                    raise RuntimeError(f"{mode} seed{seed} failed; outputs retained")
            rows.append(read(out / "summary.json"))
        return rows

    status(root, "running", seeds=seeds)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(arm, mode, gpu) for mode, gpu in [("hard", 0), ("annealed", 1)]
            ]
            rows = [r for f in futures for r in f.result()]
        verify_bound()
        for seed in seeds:
            assert read(root / f"hard-seed{seed}/initial-verification.json") == read(
                root / f"annealed-seed{seed}/initial-verification.json"
            )
        summary = {
            "runs": rows,
            "aggregate": {},
            "seconds": time.perf_counter() - started,
            "matched_initials_and_sampler_seeds": True,
            "test_id_evaluated": False,
        }
        for mode in ["hard", "annealed"]:
            selected = [r for r in rows if r["mode"] == mode]
            summary["aggregate"][mode] = {}
            for key in ["final_id", "final_ood", "best_id", "best_ood"]:
                values = [r[key]["accuracy"] for r in selected]
                summary["aggregate"][mode][key] = {
                    "mean": float(np.mean(values)),
                    "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    "n": len(values),
                }
        write_json(root / "summary.json", summary)
        status(root, "complete", models=len(rows), seconds=summary["seconds"])
    except BaseException:
        status(root, "failed_or_interrupted", traceback=traceback.format_exc())
        raise


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mode", choices=["hard", "annealed"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.mode:
        worker(read(args.config), args.output, args.mode, args.seed, args.device, args.smoke)
    else:
        campaign(args)


if __name__ == "__main__":
    main()
