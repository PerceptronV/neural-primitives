"""Immutable bounded visual-NLI comparison with all outcomes retained."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.object_selection.teachability import collision_report
from experiments.visual_nli.model import Generator, Interpreter, hard_forward_channel
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.core import BatchSchedule

ROOT = Path(__file__).resolve().parents[2]


def read(p):
    return json.loads(Path(p).read_text())


def temperatures(cfg, step):
    return tuple(
        a * (b / a) ** (step / cfg["updates"])
        for a, b in (cfg["generator_temperature"], cfg["interpreter_temperature"])
    )


def lr(cfg, step):
    warm = cfg["warmup_updates"]
    end = cfg["final_lr_ratio"]
    return cfg["learning_rate"] * (
        step / warm
        if step <= warm
        else end + (1 - end) * (1 + math.cos(math.pi * (step - warm) / (cfg["updates"] - warm))) / 2
    )


def prepare(config, out):
    cfg = read(config)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    sources = {}
    for p in [
        *list((ROOT / "experiments/visual_nli").glob("*.py")),
        *list((ROOT / "experiments/object_selection").glob("*.py")),
        *list((ROOT / "src/language_regularisation").rglob("*.py")),
    ]:
        rel = p.relative_to(ROOT)
        dest = out / "source" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        sources[str(rel)] = digest(dest)
    ds = Path(cfg["dataset"])
    ev = Path(cfg["evaluation_source"])
    binding = {
        "config_sha256": digest(out / "config.json"),
        "dataset_complete_sha256": digest(ds / "complete.json"),
        "sources": sources,
        "evaluation_files": {n: digest(ev / n) for n in ("bidirectional.json", "edit-trials.json")},
        "created_unix": time.time(),
    }
    for n in binding["evaluation_files"]:
        shutil.copy2(ev / n, out / n)
    write_json(out / "binding.json", binding)
    write_json(out / "status.json", {"stage": "prepared", "pid": os.getpid()})


def verify_binding(out):
    b = read(out / "binding.json")
    cfg = read(out / "config.json")
    assert digest(out / "config.json") == b["config_sha256"]
    assert digest(Path(cfg["dataset"]) / "complete.json") == b["dataset_complete_sha256"]
    for rel, sha in b["sources"].items():
        assert digest(out / "source" / rel) == sha, rel
    for name, sha in b["evaluation_files"].items():
        assert digest(out / name) == sha, name
    return cfg, b


@torch.inference_mode()
def caches(g, d, bank, rows, tau, device):
    g.eval()
    d.eval()
    goals = sorted({r["goal"] for r in rows})
    candidates = sorted({i for r in rows for i in r["candidates"]})
    q = torch.zeros(len(bank), g.slots, g.vocabulary, device=device)
    v = torch.zeros(len(bank), 64, device=device)
    for start in range(0, len(goals), 128):
        ix = goals[start : start + 128]
        q[ix] = g(bank[ix], tau, False)
    for start in range(0, len(candidates), 128):
        ix = candidates[start : start + 128]
        v[ix] = d.vision(bank[ix])
    return q, v


@torch.inference_mode()
def evaluate(g, d, bank, rows, tau_g, tau_d, device, *, controls=False):
    q, v = caches(g, d, bank, rows, tau_g, device)
    variants = ["hard", "soft", "no_code", "shuffle"] if controls else ["hard", "soft"]
    result = {}
    arrays = {}
    goals = torch.tensor([r["goal"] for r in rows], device=device)
    target = np.array([r["target"] for r in rows])
    base = q[goals]
    hard = F.one_hot(base.argmax(-1), g.vocabulary).float()
    generator = torch.Generator().manual_seed(2026120307)
    order = torch.randperm(len(rows), generator=generator).to(device)
    message = {
        "hard": hard,
        "soft": base,
        "no_code": torch.zeros_like(hard),
        "shuffle": hard[order],
    }
    arrays["target"] = target
    arrays["hard_codes"] = hard.argmax(-1).cpu().numpy()
    arrays["soft_codes"] = base.cpu().numpy()
    for name in variants:
        pred = []
        nll = []
        for start in range(0, len(rows), 256):
            batch = rows[start : start + 256]
            ix = torch.tensor([r["candidates"] for r in batch], device=device)
            logits = d.from_features(v[ix], message[name][start : start + 256], tau_d)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite evaluation")
            pred.extend(logits.argmax(-1).cpu().tolist())
            nll.extend(
                F.cross_entropy(
                    logits,
                    torch.as_tensor(target[start : start + 256], device=device),
                    reduction="none",
                )
                .cpu()
                .tolist()
            )
        pred = np.array(pred)
        loss = np.array(nll)
        correct = pred == target
        arrays[name + "_predicted"] = pred
        arrays[name + "_nll"] = loss
        result[name] = {
            "accuracy": float(correct.mean()),
            "correct": int(correct.sum()),
            "records": len(rows),
            "nll": float(loss.mean()),
        }
        if "group" in rows[0]:
            result[name]["groups"] = {}
            for group in sorted({r["group"] for r in rows}):
                mask = np.array([r["group"] == group for r in rows])
                result[name]["groups"][group] = {
                    "records": int(mask.sum()),
                    "accuracy": float(correct[mask].mean()),
                    "correct": int(correct[mask].sum()),
                }
    # Independent full forward versus cached feature path on a fixed, spread-out subset.
    ix = np.linspace(0, len(rows) - 1, min(32, len(rows)), dtype=int)
    cand = torch.tensor([rows[i]["candidates"] for i in ix], device=device)
    direct = d(bank[cand], hard[ix], tau_d)
    cached = d.from_features(v[cand], hard[ix], tau_d)
    torch.testing.assert_close(direct, cached, rtol=2e-5, atol=2e-5)
    assert torch.equal(direct.argmax(-1), cached.argmax(-1))
    if controls:
        image_codes = np.full((len(bank), g.slots), -1, dtype=int)
        image_codes[goals.cpu().numpy()] = hard.argmax(-1).cpu().numpy()
        result["collision"] = collision_report(rows, image_codes)
    return result, arrays


def worker(out, mode, seed, device, preflight=False):
    cfg, _binding = verify_binding(out)
    noise_scale = float(cfg.get("gumbel_noise_scale", 1.0))
    if not math.isfinite(noise_scale) or noise_scale < 0:
        raise ValueError("gumbel_noise_scale must be finite and nonnegative")
    assert mode in cfg["modes"] and seed in cfg["seeds"]
    dest = out / ("preflight" if preflight else "models") / f"{mode}-seed{seed}"
    dest.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def status(stage, **kw):
        write_json(
            dest / "status.json",
            {
                "stage": stage,
                "pid": os.getpid(),
                "elapsed_seconds": time.perf_counter() - started,
                "mode": mode,
                "seed": seed,
                **kw,
            },
        )

    try:
        status("loading")
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)
        data = load(cfg["dataset"], device, final=True)
        fit = data["train_fit"]
        bank = fit.bank
        manifest = read(Path(cfg["dataset"]) / "manifest.json")
        g = Generator(seed, cfg["slots"], cfg["vocabulary"]).to(device)
        d = Interpreter(mode, seed, cfg["slots"], cfg["vocabulary"]).to(device)
        params = list(g.parameters()) + list(d.parameters())
        opt = torch.optim.Adam(params, lr=cfg["learning_rate"])
        schedule = BatchSchedule(len(fit), cfg["batch_size"], seed_for("visual-nli-samples", seed))
        noise_rng = torch.Generator(device=device).manual_seed(seed_for("visual-nli-noise", seed))
        initial = {
            "generator": module_hash(g),
            "consumer": module_hash(d),
            "consumer_vision": module_hash(d.vision),
            "consumer_score": module_hash(d.score),
        }
        write_json(
            dest / "request.json",
            {
                "mode": mode,
                "seed": seed,
                "initial_hashes": initial,
                "binding_sha256": digest(out / "binding.json"),
                "parameters": {
                    "generator": sum(p.numel() for p in g.parameters()),
                    "interpreter": sum(p.numel() for p in d.parameters()),
                },
                "preflight": preflight,
            },
        )
        budget = cfg.get("preflight_updates", 64) if preflight else cfg["updates"]
        history = []
        valid = []
        order_hash = hashlib.sha256()
        noise_hash = hashlib.sha256()
        seen = set()
        for step in range(budget + 1):
            if step == 0 or step % cfg["validation_interval"] == 0 or step == budget:
                tau_g, tau_d = temperatures(cfg, step)
                metrics, a = evaluate(
                    g, d, bank, manifest["splits"]["val_id"], tau_g, tau_d, device
                )
                np.savez_compressed(dest / f"validation-{step}.npz", **a)
                valid.append(
                    {
                        "updates": step,
                        "generator_temperature": tau_g,
                        "interpreter_temperature": tau_d,
                        **metrics,
                    }
                )
                write_json(dest / "validation.json", valid)
                status("training", updates=step, budget=budget, validation=metrics)
            if step % cfg["checkpoint_interval"] == 0 or step == budget:
                recovery = {
                    "generator": g.state_dict(),
                    "interpreter": d.state_dict(),
                    "optimiser": opt.state_dict(),
                    "updates": step,
                    "initial_hashes": initial,
                    "generator_hash": module_hash(g),
                    "interpreter_hash": module_hash(d),
                    "sampler": {
                        "order": schedule.order,
                        "offset": schedule.offset,
                        "rng": schedule.rng.get_state(),
                        "size": schedule.size,
                        "batch_size": schedule.batch_size,
                    },
                    "noise_rng": noise_rng.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None,
                    "order_sha256": order_hash.hexdigest(),
                    "noise_sha256": noise_hash.hexdigest(),
                    "config": cfg,
                    "mode": mode,
                    "seed": seed,
                }
                torch.save(recovery, dest / f"checkpoint-{step}.pt")
            if step == budget:
                break
            one = step + 1
            tau_g, tau_d = temperatures(cfg, one)
            for group in opt.param_groups:
                group["lr"] = lr(cfg, one)
            indices = schedule.next()
            order_hash.update(indices.numpy().tobytes())
            seen.update(map(int, indices.tolist()))
            batch = fit.batch(indices, device)
            g.train()
            d.train()
            opt.zero_grad(set_to_none=True)
            u = torch.rand(
                cfg["batch_size"],
                cfg["slots"],
                cfg["vocabulary"],
                device=device,
                generator=noise_rng,
            ).clamp(torch.finfo(torch.float32).eps, 1 - torch.finfo(torch.float32).eps)
            if one <= 64:
                noise_hash.update(u.cpu().numpy().tobytes())
            noise = -torch.log(-torch.log(u))
            # Consume and hash identical draws even in the declared zero-noise control.
            if noise_scale != 1.0:
                noise = noise * noise_scale
            q = g(batch["goal"], tau_g, False, noise)
            if cfg.get("hard_forward", False):
                q = hard_forward_channel(q)
            pred = d(batch["candidates"], q, tau_d)
            loss = F.cross_entropy(pred, batch["target"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                params, cfg["gradient_clip"], error_if_nonfinite=True
            )
            opt.step()
            if one % 100 == 0 or one == budget:
                record = {
                    "updates": one,
                    "loss": float(loss),
                    "gradient_norm": float(norm),
                    "generator_temperature": tau_g,
                    "interpreter_temperature": tau_d,
                    "lr": lr(cfg, one),
                    "elapsed_seconds": time.perf_counter() - started,
                }
                history.append(record)
                write_json(dest / "training.json", history)
                status("training", budget=budget, **record)
        status("evaluating", updates=budget)
        query = {
            "old_id": manifest["splits"]["val_id"],
            "old_ood": manifest["splits"]["test_ood"],
            "bidirectional": read(out / "bidirectional.json"),
        }
        final = {}
        tau_g, tau_d = temperatures(cfg, budget)
        for name, rows in query.items():
            metrics, a = evaluate(g, d, bank, rows, tau_g, tau_d, device, controls=True)
            np.savez_compressed(dest / f"{name}.npz", **a)
            write_json(dest / f"{name}.json", metrics)
            final[name] = metrics
        assert {int(v["step"]) for v in opt.state.values()} == {budget}
        assert (
            module_hash(g) == recovery["generator_hash"]
            and module_hash(d) == recovery["interpreter_hash"]
        )
        verify_binding(out)
        summary = {
            "updates": budget,
            "mode": mode,
            "seed": seed,
            "final": final,
            "initial_hashes": initial,
            "generator_hash": module_hash(g),
            "interpreter_hash": module_hash(d),
            "order_sha256": order_hash.hexdigest(),
            "noise_first64_sha256": noise_hash.hexdigest(),
            "examples_seen": budget * cfg["batch_size"],
            "distinct_fit_records": len(seen),
            "parameters": read(dest / "request.json")["parameters"],
            "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20
            if device.startswith("cuda")
            else None,
            "elapsed_seconds": time.perf_counter() - started,
            "test_id_evaluated": False,
            "primary": "fixed final hard programme",
        }
        write_json(dest / "summary.json", summary)
        status("complete", updates=budget)
    except BaseException as exc:
        status("failed", error=repr(exc), traceback=traceback.format_exc())
        raise


def supervise(out, device):
    cfg, _ = verify_binding(out)
    try:
        for seed in cfg["seeds"]:
            for mode in cfg["modes"]:
                with (out / f"{mode}-seed{seed}.log").open("w") as log:
                    p = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "experiments.visual_nli.run",
                            "worker",
                            "--output",
                            str(out),
                            "--mode",
                            mode,
                            "--seed",
                            str(seed),
                            "--device",
                            device,
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    write_json(
                        out / "campaign-status.json",
                        {
                            "stage": "running",
                            "pid": os.getpid(),
                            "worker_pid": p.pid,
                            "mode": mode,
                            "seed": seed,
                        },
                    )
                    code = p.wait()
                if code:
                    raise RuntimeError(f"Worker {mode}/{seed} failed: exit{code}")
        subprocess.run(
            [sys.executable, "-m", "experiments.visual_nli.report", "--output", str(out)],
            check=True,
        )
        write_json(out / "campaign-status.json", {"stage": "complete", "pid": os.getpid()})
    except BaseException as exc:
        write_json(
            out / "campaign-status.json",
            {
                "stage": "failed",
                "pid": os.getpid(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("command", choices=["prepare", "worker", "supervise"])
    ap.add_argument("--config", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mode")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args()
    out = a.output.resolve()
    if a.command == "prepare":
        prepare(a.config, out)
    elif a.command == "worker":
        worker(out, a.mode, a.seed, a.device, a.preflight)
    else:
        supervise(out, a.device)


if __name__ == "__main__":
    main()
