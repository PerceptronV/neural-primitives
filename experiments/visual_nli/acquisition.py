"""Common fresh whole-message consumers of architecture-shaped frozen hard codes."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.visual_nli.model import Generator, Interpreter
from experiments.visual_nli.run import evaluate, read, verify_binding
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.core import BatchSchedule

ROOT = Path(__file__).resolve().parents[2]


def prepare(config, out):
    cfg = read(config)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    sources = {}
    for p in [
        *(ROOT / "experiments/visual_nli").glob("*.py"),
        *(ROOT / "experiments/object_selection").glob("*.py"),
        *(ROOT / "src/language_regularisation").rglob("*.py"),
    ]:
        rel = p.relative_to(ROOT)
        dest = out / "source" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        sources[str(rel)] = digest(dest)
    write_json(
        out / "binding.json",
        {
            "config_sha256": digest(out / "config.json"),
            "sources": sources,
            "created_unix": time.time(),
        },
    )


def verify(out):
    b = read(out / "binding.json")
    assert digest(out / "config.json") == b["config_sha256"]
    for name, sha in b["sources"].items():
        assert digest(out / "source" / name) == sha
    return read(out / "config.json")


def learning_rate(cfg, step):
    w = cfg["warmup_updates"]
    end = cfg["final_lr_ratio"]
    return cfg["learning_rate"] * (
        step / w
        if step <= w
        else end + (1 - end) * (1 + math.cos(math.pi * (step - w) / (cfg["updates"] - w))) / 2
    )


def worker(out, mode, gseed, dseed, device, preflight=False):
    cfg = verify(out)
    assert (
        mode in cfg["modes"] and gseed in cfg["generator_seeds"] and dseed in cfg["consumer_seeds"]
    )
    dest = out / ("preflight" if preflight else "consumers") / f"{mode}-g{gseed}-d{dseed}"
    dest.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def status(stage, **kw):
        write_json(
            dest / "status.json",
            {
                "stage": stage,
                "pid": os.getpid(),
                "elapsed_seconds": time.perf_counter() - started,
                **kw,
            },
        )

    try:
        status("loading")
        torch.set_num_threads(1)
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        source = Path(cfg["pooled_run"] if mode == "pooled" else cfg["primary_run"])
        scfg, _ = verify_binding(source)
        teacher = source / "models" / f"{mode}-seed{gseed}" / "checkpoint-24000.pt"
        sha = digest(teacher)
        saved = torch.load(teacher, map_location="cpu", weights_only=False)
        assert saved["updates"] == 24000
        g = Generator(gseed, 4, 16).to(device).eval()
        g.load_state_dict(saved["generator"])
        g.requires_grad_(False)
        ghash = module_hash(g)
        assert ghash == saved["generator_hash"]
        d = Interpreter("whole", seed_for("visual-nli-fresh-D", dseed), 4, 16).to(device)
        initial = module_hash(d)
        assert initial != saved["interpreter_hash"]
        opt = torch.optim.Adam(d.parameters(), lr=cfg["learning_rate"])
        fit = load(scfg["dataset"], device, final=True)["train_fit"]
        bank = fit.bank
        manifest = read(Path(scfg["dataset"]) / "manifest.json")
        schedule = BatchSchedule(
            len(fit), cfg["batch_size"], seed_for("visual-nli-fresh-sampling", dseed)
        )
        q = torch.zeros(len(bank), 4, 16, device=device)
        goals = sorted(set(map(int, fit.goal.cpu().tolist())))
        with torch.inference_mode():
            for start in range(0, len(goals), 128):
                ix = goals[start : start + 128]
                q[ix] = g(bank[ix], 0.5, True)
        assert torch.all(q[goals].sum(-1) == 1) and not q.requires_grad
        request = {
            "mode": mode,
            "generator_seed": gseed,
            "consumer_seed": dseed,
            "source_checkpoint": str(teacher),
            "source_checkpoint_sha256": sha,
            "generator_hash": ghash,
            "initial_consumer_hash": initial,
            "fresh_consumer_parameters": sum(p.numel() for p in d.parameters()),
            "preflight": preflight,
        }
        write_json(dest / "request.json", request)
        budget = 512 if preflight else cfg["updates"]
        ages = set(cfg["validation_updates"]) | {budget}
        valid = []
        train = []
        orderhash = hashlib.sha256()
        seen = set()
        unique = set()
        for step in range(budget + 1):
            if step in ages:
                metrics, a = evaluate(
                    g,
                    d,
                    bank,
                    manifest["splits"]["val_id"],
                    0.5,
                    cfg["interpreter_temperature"],
                    device,
                )
                valid.append(
                    {
                        "updates": step,
                        "examples_seen": step * cfg["batch_size"],
                        "distinct_records": len(seen),
                        "distinct_canonical_examples": len(unique),
                        **metrics,
                    }
                )
                write_json(dest / "validation.json", valid)
                np.savez_compressed(dest / f"validation-{step}.npz", **a)
                status("training", updates=step, budget=budget, validation=metrics)
            if step == budget:
                break
            one = step + 1
            for group in opt.param_groups:
                group["lr"] = learning_rate(cfg, one)
            indices = schedule.next()
            orderhash.update(indices.numpy().tobytes())
            ii = indices.tolist()
            seen.update(ii)
            unique.update(fit.example_ids[i] for i in ii)
            indices = indices.to(device)
            d.train()
            opt.zero_grad(set_to_none=True)
            prediction = d(
                bank[fit.candidates[indices]], q[fit.goal[indices]], cfg["interpreter_temperature"]
            )
            loss = F.cross_entropy(prediction, fit.target[indices])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                d.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
            )
            opt.step()
            if one % 128 == 0 or one == budget:
                row = {
                    "updates": one,
                    "loss": float(loss.detach()),
                    "gradient_norm": float(norm),
                    "lr": learning_rate(cfg, one),
                    "elapsed_seconds": time.perf_counter() - started,
                }
                train.append(row)
                write_json(dest / "training.json", train)
                status("training", budget=budget, **row)
        assert {int(v["step"]) for v in opt.state.values()} == {budget}
        assert module_hash(g) == ghash and all(p.grad is None for p in g.parameters())
        status("evaluating", updates=budget)
        newdir = Path(cfg["primary_run"]) / "confirmation-bank"
        complete = read(newdir / "complete.json")
        assert (
            digest(newdir / "images.npy") == complete["images_sha256"]
            and digest(newdir / "manifest.json") == complete["manifest_sha256"]
        )
        new = read(newdir / "manifest.json")
        newbank = torch.from_numpy(np.load(newdir / "images.npy")).permute(0, 3, 1, 2).to(device)
        final = {}
        for name, bb, rr in [
            ("old_id", bank, manifest["splits"]["val_id"]),
            ("old_ood", bank, manifest["splits"]["test_ood"]),
            ("bidirectional", bank, read(source / "bidirectional.json")),
            ("confirmation", newbank, new["rows"]),
        ]:
            metrics, a = evaluate(
                g, d, bb, rr, 0.5, cfg["interpreter_temperature"], device, controls=True
            )
            np.savez_compressed(dest / f"{name}.npz", **a)
            write_json(dest / f"{name}.json", metrics)
            final[name] = metrics
        assert digest(teacher) == sha and module_hash(g) == ghash
        verify(out)
        torch.save(
            {
                "interpreter": d.state_dict(),
                "optimiser": opt.state_dict(),
                "updates": budget,
                "source_checkpoint": str(teacher),
                "source_checkpoint_sha256": sha,
                "generator_hash": ghash,
                "interpreter_hash": module_hash(d),
                "sampler": {
                    "order": schedule.order,
                    "offset": schedule.offset,
                    "rng": schedule.rng.get_state(),
                },
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device),
                "config": cfg,
            },
            dest / "final.pt",
        )
        write_json(
            dest / "summary.json",
            {
                **request,
                "updates": budget,
                "examples_seen": budget * cfg["batch_size"],
                "distinct_records": len(seen),
                "distinct_canonical_examples": len(unique),
                "order_sha256": orderhash.hexdigest(),
                "final_consumer_hash": module_hash(d),
                "generator_unchanged": True,
                "final": final,
                "elapsed_seconds": time.perf_counter() - started,
                "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            },
        )
        status("complete", updates=budget)
    except BaseException as e:
        status("failed", error=repr(e), traceback=traceback.format_exc())
        raise


def alive(pid):
    p = Path(f"/proc/{pid}/stat")
    return p.exists() and p.read_text().split(") ", 1)[1].split()[0] != "Z"


def supervise(out, device, wait_pid):
    cfg = verify(out)
    while True:
        states = [
            read(Path(cfg[k]) / "campaign-status.json") for k in ("primary_run", "pooled_run")
        ]
        if any(s.get("stage") == "failed" for s in states):
            raise RuntimeError(f"Incomplete source teachers: {states}")
        if all(s.get("stage") == "complete" for s in states) and (
            not wait_pid or not alive(wait_pid)
        ):
            break
        write_json(
            out / "status.json",
            {
                "stage": "waiting_for_source_training_and_gpu",
                "pid": os.getpid(),
                "wait_pid": wait_pid,
            },
        )
        time.sleep(20)
    jobs = list(product(cfg["generator_seeds"], cfg["modes"], cfg["consumer_seeds"]))
    active = {}
    completed = []
    while jobs or active:
        for key, (p, log) in list(active.items()):
            code = p.poll()
            if code is not None:
                log.close()
                del active[key]
                if code:
                    raise RuntimeError(f"Acquisition failed {key}: exit{code}")
                completed.append(key)
        while jobs and len(active) < 2:
            gs, mode, ds = jobs.pop(0)
            key = f"{mode}-g{gs}-d{ds}"
            log = (out / f"{key}.log").open("w")
            p = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "experiments.visual_nli.acquisition",
                    "worker",
                    "--output",
                    str(out),
                    "--mode",
                    mode,
                    "--gseed",
                    str(gs),
                    "--dseed",
                    str(ds),
                    "--device",
                    device,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            active[key] = (p, log)
        write_json(
            out / "status.json",
            {
                "stage": "acquiring",
                "pid": os.getpid(),
                "completed": completed,
                "active": {k: p.pid for k, (p, l) in active.items()},
                "pending": len(jobs),
            },
        )
        time.sleep(5)
    subprocess.run(
        [sys.executable, "-m", "experiments.visual_nli.acquisition_report", "--output", str(out)],
        check=True,
    )
    write_json(out / "status.json", {"stage": "complete", "pid": os.getpid(), "consumers": 36})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "worker", "supervise"])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--mode")
    ap.add_argument("--gseed", type=int)
    ap.add_argument("--dseed", type=int)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--wait-pid", type=int, default=0)
    a = ap.parse_args()
    if a.command == "prepare":
        prepare(a.config, a.output)
    elif a.command == "worker":
        worker(a.output, a.mode, a.gseed, a.dseed, a.device, a.preflight)
    else:
        try:
            supervise(a.output, a.device, a.wait_pid)
        except BaseException as e:
            write_json(
                a.output / "status.json", {"stage": "failed", "error": repr(e), "pid": os.getpid()}
            )
            raise


if __name__ == "__main__":
    main()
