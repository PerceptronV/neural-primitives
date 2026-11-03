"""Serial, one-GPU 300M-token pilot with recoverable state and durable progress."""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .data import FILES, TokenStream, atomic_json, digest, verify
from .model import LanguageModel, parameter_count

ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(UTC).isoformat()


def source_hashes():
    return {
        str(p.relative_to(ROOT)): digest(p)
        for p in sorted((ROOT / "experiments/discrete_lm").glob("*.py"))
    }


def atomic_save(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def lr_at(step, total, config):
    if not 0 < config["warmup_steps"] < total:
        raise ValueError("Warmup must fit strictly inside the total run")
    if step <= config["warmup_steps"]:
        return config["lr"] * step / config["warmup_steps"]
    phase = (step - config["warmup_steps"]) / (total - config["warmup_steps"])
    return (
        config["min_lr"] + (config["lr"] - config["min_lr"]) * (1 + math.cos(math.pi * phase)) / 2
    )


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state(state["cuda"].cpu())


def batch(stream, start, count, config):
    x, y = stream.batch(start, count, config["microbatch"], config["model"]["context"])
    return [torch.from_numpy(a).pin_memory().to("cuda", non_blocking=True) for a in (x, y)]


@torch.no_grad()
def evaluate(model, stream, config):
    previous = model.training
    rng = rng_state()
    model.eval()
    total = config["val_tokens"]
    loss, correct = 0.0, 0
    size = config["microbatch"] * config["model"]["context"]
    for start in range(0, total, size):
        n = min(size, total - start)
        x, y = batch(stream, start, n, config)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            value = torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum"
            )
        loss += value.item()
        correct += ((logits.argmax(-1) == y) & (y != -100)).sum().item()
    model.train(previous)
    restore_rng(rng)
    return {
        "val_loss": loss / total,
        "val_accuracy": correct / total,
        "val_tokens": total,
        "val_perplexity": math.exp(loss / total),
    }


@torch.no_grad()
def probe(model, stream, config, previous_codes):
    """Per-slot empirical mode usage and surrogate entropy on a fixed dev prefix."""
    if model.variant == "continuous":
        return [], None
    model.eval()
    n = config["probe_sequences"] * config["model"]["context"]
    tokens = stream.read(0, n).reshape(config["probe_sequences"], config["model"]["context"])
    x = torch.from_numpy(tokens).to("cuda")
    stats, codes = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.embedding(x)
        for index, (block, boundary) in enumerate(zip(model.blocks, model.boundaries)):
            h = block(h)
            probabilities = boundary.state.probabilities(h)
            ids = probabilities.argmax(-1)
            counts = (
                torch.nn.functional.one_hot(ids, config["model"]["alphabet"]).float().sum((0, 1))
            )
            freq = counts / counts.sum(-1, keepdim=True)
            entropy = -(freq * freq.clamp_min(1e-30).log2()).sum(-1)
            ids_cpu = ids.cpu().numpy().astype(np.uint8)
            stats.append(
                {
                    "layer": index,
                    "mean_slot_entropy_bits": entropy.mean().item(),
                    "mean_used_symbols": (counts > 0).float().sum(-1).mean().item(),
                    "probability_entropy_bits": (
                        -(probabilities * probabilities.clamp_min(1e-30).log2()).sum(-1)
                    )
                    .mean()
                    .item(),
                    "mean_max_probability": probabilities.max(-1).values.mean().item(),
                    "mode_churn": None
                    if previous_codes is None
                    else float(np.mean(ids_cpu != previous_codes[index])),
                }
            )
            codes.append(ids_cpu)
            state = boundary.state(h)
            h = boundary.embed(state.flatten(-2))
    model.train()
    return stats, np.stack(codes)


def gradient_metrics(model):
    groups = [(f"block_{i}", block) for i, block in enumerate(model.blocks)]
    groups += [(f"boundary_{i}", boundary) for i, boundary in enumerate(model.boundaries)]
    groups += [("embedding", model.embedding), ("head", model.head)]
    return {
        name: torch.linalg.vector_norm(
            torch.stack(
                [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
            )
        ).item()
        for name, module in groups
    }


def train(config, variant, output, resume=None):
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["gpu_uuid"]:
        raise ValueError("Worker must be pinned to the declared GPU UUID")
    if torch.cuda.device_count() != 1:
        raise ValueError("Exactly one visible GPU required; keep the other GPU free")
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed(config["seed"])
    hashes = source_hashes()
    corpus = verify(config["data_root"])
    train_stream = TokenStream([Path(config["data_root"]) / f for f in FILES[:-1]])
    val_stream = TokenStream([Path(config["data_root"]) / FILES[-1]])
    if config["train_tokens"] + 1 > train_stream.ends[-1]:
        raise ValueError("Training budget exceeds the pinned stream")
    total_steps = math.ceil(config["train_tokens"] / config["batch_tokens"])
    lr_at(1, total_steps, config)
    model = LanguageModel(config["model"], variant).cuda()
    optimiser = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if p.ndim >= 2],
                "weight_decay": config["weight_decay"],
            },
            {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=config["lr"],
        betas=tuple(config["betas"]),
        eps=1e-8,
        fused=True,
    )
    manifest = {
        "variant": variant,
        "config": config,
        "source_hashes": hashes,
        "dataset": corpus,
        "param_count": parameter_count(model),
        "started_at": now(),
        "pid": os.getpid(),
        "gpu_name": torch.cuda.get_device_name(),
        "gpu_uuid": config["gpu_uuid"],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "resume_from": None if resume is None else str(resume),
    }
    atomic_json(output / "manifest.json", manifest)
    atomic_json(
        output / "status.json",
        {"state": "initialising", "step": 0, "tokens": 0, "pid": os.getpid()},
    )
    step, seen, best_loss, best_step, history, previous_codes = 0, 0, math.inf, None, [], None
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if (
            saved["config"] != config
            or saved["variant"] != variant
            or saved["source_hashes"] != hashes
        ):
            raise ValueError("Incompatible recovery source/configuration")
        if saved["dataset"] != corpus:
            raise ValueError("Incompatible recovery corpus")
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        restore_rng(saved["rng"])
        step, seen = saved["step"], saved["tokens"]
        best_loss, best_step, history = saved["best_loss"], saved["best_step"], saved["history"]
        previous_codes = saved["previous_codes"]
        if seen >= config["train_tokens"]:
            raise ValueError("Run is already complete")
        shutil.copy2(Path(resume).parent / "best-validation.pt", output / "best-validation.pt")
    compiled = torch.compile(model, dynamic=False) if config["compile"] else model
    atomic_json(
        output / "status.json",
        {
            "state": "initial_validation",
            "step": step,
            "tokens": seen,
            "pid": os.getpid(),
            "gpu_uuid": config["gpu_uuid"],
        },
    )
    trace_path = output / "train.jsonl"
    gradient_path = output / "gradients.jsonl"

    def assess_and_save():
        nonlocal best_loss, best_step, previous_codes
        metrics = evaluate(model, val_stream, config)
        latent, previous_codes = probe(model, val_stream, config, previous_codes)
        row = dict(
            step=step,
            tokens=seen,
            wall_seconds=time.monotonic() - started,
            **metrics,
            categorical=latent,
        )
        if not math.isfinite(metrics["val_loss"]):
            raise ValueError("Non-finite validation loss")
        history.append(row)
        atomic_json(output / "validation.json", history)
        if previous_codes is not None:
            np.savez_compressed(output / f"probe-{step:06d}.npz", codes=previous_codes)
        selected = metrics["val_loss"] < best_loss
        if selected:
            best_loss, best_step = metrics["val_loss"], step
            atomic_save(
                output / "best-validation.pt",
                {
                    "model": model.state_dict(),
                    "variant": variant,
                    "config": config,
                    "source_hashes": hashes,
                    "dataset": corpus,
                    "step": step,
                    "tokens": seen,
                    "validation": metrics,
                },
            )
        state = {
            "model": model.state_dict(),
            "optimiser": optimiser.state_dict(),
            "rng": rng_state(),
            "step": step,
            "tokens": seen,
            "config": config,
            "variant": variant,
            "source_hashes": hashes,
            "dataset": corpus,
            "best_loss": best_loss,
            "best_step": best_step,
            "history": history,
            "previous_codes": previous_codes,
        }
        atomic_save(output / "latest.pt", state)
        atomic_json(
            output / "status.json",
            {
                "state": "training",
                "step": step,
                "total_steps": total_steps,
                "tokens": seen,
                "token_budget": config["train_tokens"],
                "validation": metrics,
                "best_step": best_step,
                "best_loss": best_loss,
                "pid": os.getpid(),
                "updated_at": now(),
                "gpu_uuid": config["gpu_uuid"],
            },
        )
        print(json.dumps(dict(event="validation", **row)), flush=True)

    if not resume:
        assess_and_save()
    torch.cuda.reset_peak_memory_stats()
    with trace_path.open("x") as trace, gradient_path.open("x") as gradient_file:
        while seen < config["train_tokens"]:
            tick = time.monotonic()
            step += 1
            model.train()
            optimiser.zero_grad(set_to_none=True)
            lr = lr_at(step, total_steps, config)
            for group in optimiser.param_groups:
                group["lr"] = lr
            update_tokens = min(config["batch_tokens"], config["train_tokens"] - seen)
            size = config["microbatch"] * config["model"]["context"]
            summed_loss = torch.zeros((), device="cuda")
            for offset in range(0, update_tokens, size):
                n = min(size, update_tokens - offset)
                x, y = batch(train_stream, seen + offset, n, config)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = compiled(x, y) / update_tokens
                summed_loss += loss.detach()
                loss.backward()
            if step == 1 or step % 10 == 0 or step == total_steps:
                gradients = gradient_metrics(model)
                if any(not math.isfinite(x) for x in gradients.values()):
                    raise ValueError("Non-finite layer gradients")
                gradient_file.write(
                    json.dumps(dict(step=step, tokens=seen + update_tokens, **gradients)) + "\n"
                )
                gradient_file.flush()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["clip"], error_if_nonfinite=True
            )
            optimiser.step()
            torch.cuda.synchronize()
            elapsed = time.monotonic() - tick
            seen += update_tokens
            row = {
                "step": step,
                "tokens": seen,
                "train_loss": summed_loss.item(),
                "lr": lr,
                "gradient_norm": norm.item(),
                "step_seconds": elapsed,
                "tokens_per_second": update_tokens / elapsed,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                "wall_seconds": time.monotonic() - started,
            }
            if not math.isfinite(row["train_loss"]):
                raise ValueError("Non-finite training loss")
            trace.write(json.dumps(row) + "\n")
            trace.flush()
            atomic_json(
                output / "progress.json",
                dict(
                    **row,
                    pid=os.getpid(),
                    updated_at=now(),
                    token_budget=config["train_tokens"],
                    total_steps=total_steps,
                    gpu_uuid=config["gpu_uuid"],
                ),
            )
            if step <= 3 or step % 10 == 0 or step == total_steps:
                print(json.dumps(dict(event="training", **row)), flush=True)
            if step % config["eval_every"] == 0 or seen == config["train_tokens"]:
                assess_and_save()
    summary = {
        "variant": variant,
        "parameters": parameter_count(model),
        "steps": step,
        "tokens": seen,
        "best_step": best_step,
        "best_val_loss": best_loss,
        "final_validation": history[-1],
        "wall_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "source_hashes": hashes,
        "latest_sha256": digest(output / "latest.pt"),
        "best_sha256": digest(output / "best-validation.pt"),
        "finished_at": now(),
    }
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "status.json", dict(state="complete", **summary))
    return summary


def plot_suite(output, names):
    from language_regularisation.analysis.figures import save_figure, use_headless

    plt = use_headless()
    fig, ax = plt.subplots(figsize=(7, 4))
    rows = []
    for name in names:
        history = json.loads((output / name / "validation.json").read_text())
        ax.plot([r["tokens"] / 1e6 for r in history], [r["val_loss"] for r in history], label=name)
        rows.extend(
            {
                "model": name,
                "step": r["step"],
                "tokens": r["tokens"],
                "val_loss": r["val_loss"],
                "val_accuracy": r["val_accuracy"],
            }
            for r in history
        )
    ax.set(xlabel="Training tokens (millions)", ylabel="Validation cross-entropy (nats)")
    ax.legend()
    save_figure(
        fig,
        output / "validation-curves.pdf",
        title="300M-token categorical LM pilot",
        data=rows,
        close=True,
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    rows = []
    for name in names:
        values = [
            json.loads(line) for line in (output / name / "train.jsonl").read_text().splitlines()
        ]
        ax.plot(
            [r["tokens"] / 1e6 for r in values], [r["gradient_norm"] for r in values], label=name
        )
        rows.extend(
            {
                "model": name,
                "step": r["step"],
                "tokens": r["tokens"],
                "gradient_norm": r["gradient_norm"],
            }
            for r in values
        )
    ax.set(
        xlabel="Training tokens (millions)", ylabel="Gradient norm before clipping", yscale="log"
    )
    ax.legend()
    save_figure(
        fig, output / "gradient-curves.pdf", title="Pilot gradient norms", data=rows, close=True
    )


def suite(config, config_path, output, preflight_only=False):
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "source"
    (snapshot / "experiments").mkdir(parents=True)
    shutil.copytree(
        ROOT / "experiments/discrete_lm",
        snapshot / "experiments/discrete_lm",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy2(config_path, output / "config.json")
    hashes = source_hashes()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except subprocess.CalledProcessError:
        commit = None
    atomic_json(
        output / "manifest.json",
        {
            "config": config,
            "source_hashes": hashes,
            "git_commit": commit,
            "started_at": now(),
            "pid": os.getpid(),
            "preflight_only": preflight_only,
        },
    )
    summaries = []
    names = []
    for variant in config["models"]:
        name = variant
        names.append(name)
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=config["gpu_uuid"],
            PYTHONPATH=str(snapshot) + os.pathsep + str(ROOT) + os.pathsep + str(ROOT / "src"),
            OMP_NUM_THREADS="8",
            MKL_NUM_THREADS="8",
            TORCHINDUCTOR_CACHE_DIR=str(Path.home() / ".cache/language-regularisation-lm/inductor"),
            TRITON_CACHE_DIR=str(Path.home() / ".cache/language-regularisation-lm/triton"),
        )
        run_config = copy.deepcopy(config)
        if preflight_only:
            run_config.update(
                train_tokens=3 * config["batch_tokens"],
                warmup_steps=1,
                eval_every=3,
                val_tokens=16384,
                probe_sequences=2,
            )
        worker_config = output / f"{name}-config.json"
        atomic_json(worker_config, run_config)
        with (output / f"{name}.log").open("x") as log:
            command = [
                sys.executable,
                "-u",
                "-m",
                "experiments.discrete_lm.run",
                "train",
                "--config",
                str(worker_config),
                "--variant",
                variant,
                "--output",
                str(output / name),
            ]
            worker = subprocess.Popen(
                command, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            atomic_json(
                output / "status.json",
                {
                    "state": "running",
                    "active": variant,
                    "pid": os.getpid(),
                    "worker_pid": worker.pid,
                    "command": command,
                    "gpu_uuid": config["gpu_uuid"],
                    "reserved_gpu_uuid": config["reserved_gpu_uuid"],
                    "completed": [s["variant"] for s in summaries],
                    "updated_at": now(),
                },
            )
            code = worker.wait()
        if code != 0:
            raise RuntimeError(f"{variant} exited {code}; retained {output / name}, queue stopped")
        summary = json.loads((output / name / "summary.json").read_text())
        if summary["tokens"] != run_config["train_tokens"] or summary["source_hashes"] != hashes:
            raise ValueError("Worker terminal budget/source mismatch")
        for file, field in [("latest.pt", "latest_sha256"), ("best-validation.pt", "best_sha256")]:
            if digest(output / name / file) != summary[field]:
                raise ValueError("Worker terminal checkpoint checksum mismatch")
        summaries.append(summary)
        atomic_json(output / "results.json", summaries)
        if not preflight_only:
            plot_suite(output, names)
    atomic_json(
        output / "status.json",
        {
            "state": "complete",
            "completed": config["models"],
            "finished_at": now(),
            "preflight_only": preflight_only,
            "gpu_uuid": config["gpu_uuid"],
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "suite", "preflight"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=["hard", "soft", "continuous"])
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refuse to alter existing output: {output}")
    lock = None
    if args.command != "train":
        lock_path = Path.home() / ".cache/language-regularisation-lm" / f"{config['gpu_uuid']}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = lock_path.open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        if args.command == "train":
            train(config, args.variant, output, args.resume_from)
        else:
            suite(config, args.config, output, preflight_only=args.command == "preflight")
    except BaseException:
        if output.exists():
            atomic_json(
                output / "failure.json",
                {"time": now(), "pid": os.getpid(), "traceback": traceback.format_exc()},
            )
            atomic_json(
                output / "status.json", {"state": "failed", "time": now(), "pid": os.getpid()}
            )
        raise


if __name__ == "__main__":
    main()
