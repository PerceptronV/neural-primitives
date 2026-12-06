"""Paired exact-meta versus competence-anchor study; no semantic labels enter training."""

import argparse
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
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.object_selection.model import SelectionAdapter, SelectionConsumer
from experiments.object_selection.run import producer
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.core import TrainConfig
from language_regularisation.training.meta import meta_objective

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def runtime_identity():
    return {
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_file": torch.__file__,
        "numpy_version": np.__version__,
    }


def assert_runtime(expected, actual=None):
    actual = runtime_identity() if actual is None else actual
    keys = ["python_prefix", "torch_version", "torch_cuda_version", "numpy_version"]
    mismatch = {
        k: {"expected": expected[k], "actual": actual[k]} for k in keys if expected[k] != actual[k]
    }
    if mismatch:
        raise RuntimeError(f"Scientific runtime mismatch: {mismatch}")


def runtime():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def snapshot(out, cfg):
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(cfg)
    cfg["runtime_identity"] = runtime_identity()
    for key in ["parent", "dataset", "evaluation"]:
        cfg[key] = str((ROOT / cfg[key]).resolve())
    write_json(out / "config.json", cfg)
    paths = list((ROOT / "src/language_regularisation").rglob("*.py"))
    paths += list((ROOT / "experiments/object_selection").glob("*.py"))
    paths += [
        ROOT / "scripts" / name
        for name in [
            "meta_structure_train.py",
            "meta_structure_report.py",
            "meta_structure_frozen.py",
            "meta_structure_audit.py",
            "meta_structure_endpoint_edits.py",
            "run_shape_teachability.py",
            "report_shape_teachability.py",
        ]
    ]
    sources = {}
    for path in paths:
        rel = path.relative_to(ROOT)
        dest = out / "source" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        sources[str(rel)] = digest(dest)
    write_json(
        out / "binding.json",
        {
            "sources": sources,
            "parent_sha256": digest(cfg["parent"]),
            "dataset_complete_sha256": digest(Path(cfg["dataset"]) / "complete.json"),
            "created_unix": time.time(),
        },
    )
    return cfg


def verify(out):
    cfg, binding = read(out / "config.json"), read(out / "binding.json")
    if "runtime_identity" in cfg:
        assert_runtime(cfg["runtime_identity"])
    assert digest(cfg["parent"]) == cfg["parent_sha256"] == binding["parent_sha256"]
    assert digest(Path(cfg["dataset"]) / "complete.json") == binding["dataset_complete_sha256"]
    for rel, sha in binding["sources"].items():
        assert digest(out / "source" / rel) == sha, rel
    return cfg, binding


def gradient(p):
    values = [v.grad.detach().flatten().double() for v in p.parameters() if v.grad is not None]
    assert len(values) == len(list(p.parameters()))
    g = torch.cat(values)
    if not torch.isfinite(g).all():
        raise FloatingPointError("Nonfinite producer gradient")
    return g


def models(cfg, device):
    saved = torch.load(cfg["parent"], map_location="cpu", weights_only=False)
    p = producer("learned", saved["config"], 0, device).eval()
    p.load_state_dict(saved["producer"])
    c = SelectionConsumer("learned", 4, 4).to(device).eval()
    c.load_state_dict(saved["consumer"])
    c.requires_grad_(False)
    assert module_hash(p) == saved["producer_hash"] and module_hash(c) == saved["consumer_hash"]
    return p, c, saved


def query(data, cfg, seed, iteration):
    rng = torch.Generator().manual_seed(seed_for("outer-query", seed, iteration))
    ids = torch.randperm(len(data["train_outer_query"]), generator=rng)[: cfg["query_records"]]
    return data["train_outer_query"].subset(ids), ids.tolist()


def meta(p, data, q, cfg, seed, iteration, device):
    tc = TrainConfig(
        updates=cfg["inner_updates"],
        batch_size=cfg["inner_batch"],
        learning_rate=cfg["inner_lr"],
        gradient_clip=cfg["gradient_clip"],
        checkpoints=(cfg["inner_updates"],),
        query_batch_size=64,
        device=device,
        checkpoint_activations=True,
    )
    seeds = tuple(
        seed_for("outer-learner", seed, iteration, j) for j in range(cfg["meta_learners"])
    )
    return meta_objective(
        p,
        lambda: SelectionConsumer("learned", 4, 4),
        SelectionAdapter(),
        data["train_fit"],
        q,
        tc,
        seeds=seeds,
        backward=True,
    )


def anchor(p, c, q, device):
    batch = q.batch(slice(0, len(q)), device)
    return F.cross_entropy(
        c(batch["candidates"], p(batch["goal"]).validate(hard=True)), batch["target"]
    )


def calibrate(out, seed, device):
    cfg, _binding = verify(out)
    dest = out / "calibration" / str(seed)
    dest.mkdir(parents=True, exist_ok=False)
    p, c, saved = models(cfg, device)
    data = load(cfg["dataset"], device, final=False)
    q, ids = query(data, cfg, seed, 0)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    loss, record = meta(p, data, q, cfg, seed, 0, device)
    gm = gradient(p)
    p.zero_grad(set_to_none=True)
    a = anchor(p, c, q, device)
    a.backward()
    ga = gradient(p)
    ratio = float(gm.norm() / ga.norm())
    if not np.isfinite(ratio) or ratio <= 0:
        raise FloatingPointError("Invalid training-only anchor calibration")
    assert module_hash(p) == saved["producer_hash"] and module_hash(c) == saved["consumer_hash"]
    write_json(
        dest / "result.json",
        {
            "seed": seed,
            "anchor_weight": ratio,
            "meta_loss": float(loss),
            "anchor_loss": float(a.detach()),
            "meta_grad_norm": float(gm.norm()),
            "anchor_grad_norm": float(ga.norm()),
            "gradient_cosine": float(torch.dot(gm, ga) / (gm.norm() * ga.norm())),
            "query_indices": ids,
            "meta_record": record,
            "producer_unchanged": True,
            "resident_unchanged": True,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        },
    )
    print(json.dumps(read(dest / "result.json")), flush=True)


def train(out, condition, seed, device):
    cfg, binding = verify(out)
    assert condition in cfg["conditions"] and seed in cfg["outer_seeds"]
    label = f"{condition}_{seed}"
    dest = out / "training" / label
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "sources").symlink_to(out / "source", target_is_directory=True)
    calibration = read(out / "calibration" / str(seed) / "result.json")
    weight = calibration["anchor_weight"]
    p, c, saved = models(cfg, device)
    data = load(cfg["dataset"], device, final=False)
    optimiser = torch.optim.Adam(p.parameters(), lr=cfg["producer_lr"])
    write_json(
        dest / "request.json",
        {
            "condition": condition,
            "seed": seed,
            "config": cfg,
            "binding": binding,
            "calibration_sha256": digest(out / "calibration" / str(seed) / "result.json"),
            "initial_producer_hash": module_hash(p),
            "fixed_resident_hash": module_hash(c),
            "anchor_weight": weight,
            "runtime_identity": runtime_identity(),
        },
    )
    started = time.perf_counter()
    logs = []
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for iteration in range(cfg["outer_updates"]):
            write_json(
                dest / "status.json",
                {
                    "stage": "training",
                    "iteration": iteration,
                    "pid": os.getpid(),
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
            q, ids = query(data, cfg, seed, iteration)
            optimiser.zero_grad(set_to_none=True)
            record = {
                "iteration": iteration,
                "query_indices": ids,
                "condition": condition,
                "seed": seed,
            }
            if condition != "anchor":
                loss, m = meta(p, data, q, cfg, seed, iteration, device)
                record.update(
                    meta_loss=float(loss), meta_record=m, meta_grad_norm=float(gradient(p).norm())
                )
            if condition != "meta":
                a = anchor(p, c, q, device)
                (weight * a).backward()
                record["anchor_loss"] = float(a.detach())
            g = gradient(p)
            record["combined_grad_norm"] = float(g.norm())
            torch.nn.utils.clip_grad_norm_(
                p.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
            )
            optimiser.step()
            record["producer_hash"] = module_hash(p)
            record["elapsed_seconds"] = time.perf_counter() - started
            logs.append(record)
            write_json(dest / "training.json", logs)
            if (iteration + 1) % 16 == 0 or iteration + 1 == cfg["outer_updates"]:
                torch.save(
                    {
                        "producer": p.state_dict(),
                        "optimiser": optimiser.state_dict(),
                        "iteration": iteration + 1,
                        "condition": condition,
                        "seed": seed,
                        "anchor_weight": weight,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device),
                    },
                    dest / f"recovery-{iteration + 1}.pt",
                )
        assert module_hash(c) == saved["consumer_hash"]
        assert {int(v["step"]) for v in optimiser.state.values()} == {cfg["outer_updates"]}
        torch.save(
            {
                "producer": p.state_dict(),
                "consumer": None,
                "producer_hash": module_hash(p),
                "consumer_hash": None,
                "config": {
                    **saved["config"],
                    "experiment": cfg["experiment"],
                    "objective": condition,
                    "meta_structure_protocol": cfg,
                },
                "condition": "learned",
                "training": {
                    "costs": {
                        "outer_updates": cfg["outer_updates"],
                        "meta_inner_updates": 0
                        if condition == "anchor"
                        else cfg["outer_updates"] * cfg["meta_learners"] * cfg["inner_updates"],
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                },
                "binding": binding,
            },
            dest / "checkpoint.pt",
        )
        write_json(
            dest / "status.json",
            {
                "stage": "complete",
                "iterations": cfg["outer_updates"],
                "pid": os.getpid(),
                "elapsed_seconds": time.perf_counter() - started,
                "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            },
        )
        verify(out)
    except BaseException as exc:
        write_json(
            dest / "status.json",
            {
                "stage": "failed",
                "pid": os.getpid(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


def launch_subprocess(out, mode, device, *, condition=None, seed=None):
    name = "-".join(str(x) for x in (mode, condition, seed) if x is not None)
    cmd = [sys.executable, __file__, mode, "--output", str(out), "--device", device]
    if condition is not None:
        cmd += ["--condition", condition]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    with (out / f"{name}.log").open("w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        write_json(
            out / "status.json",
            {
                "stage": mode,
                "condition": condition,
                "seed": seed,
                "pid": os.getpid(),
                "worker_pid": p.pid,
            },
        )
        if p.wait() != 0:
            raise RuntimeError(f"{name} failed; see log")


def assessment_config(cfg, out, old):
    if digest(cfg["parent"]) != cfg["parent_sha256"]:
        raise RuntimeError("Assessment parent checkpoint hash mismatch")
    expected = cfg.get("expected_parent_resident_id")
    if expected is None:
        historical = Path(old["conditions"]["original"]["checkpoint"]).resolve()
        if Path(cfg["parent"]).resolve() != historical:
            raise ValueError("A new parent requires explicit expected_parent_resident_id")
        expected = 5810 / 5824
    conditions = {"original": {"checkpoint": cfg["parent"], "sha256": cfg["parent_sha256"]}}
    for seed in cfg["outer_seeds"]:
        for condition in cfg["conditions"]:
            label = f"{condition}_{seed}"
            ck = out / "training" / label / "checkpoint.pt"
            assert read(ck.parent / "status.json")["stage"] == "complete"
            conditions[label] = {"checkpoint": str(ck), "sha256": digest(ck)}
    return {
        **old,
        "experiment": cfg["experiment"] + "-acquisition",
        "conditions": conditions,
        "consumer_seeds": cfg["assessment_seeds"],
        "updates": cfg["assessment_updates"],
        "checkpoints": cfg["assessment_ages"],
        "batch_size": cfg["assessment_batch"],
        "expected_original_resident_id": expected,
        "runtime_identity": cfg.get("runtime_identity", runtime_identity()),
        "selection": "Fixed16384-update assessment; same batch16 as meta inner loop; no G selection",
    }


def assessment(out, device):
    from scripts.run_shape_teachability import prepare

    cfg, _binding = verify(out)
    old = read(Path(cfg["evaluation"]) / "config.json")
    acq = assessment_config(cfg, out, old)
    conditions = acq["conditions"]
    write_json(out / "assessment-config.json", acq)
    prep = out / "acquisition"
    prepare(out / "assessment-config.json", prep)
    for seed in cfg["assessment_seeds"]:
        for label in conditions:
            cmd = [
                sys.executable,
                str(out / "source/scripts/run_shape_teachability.py"),
                "worker",
                "--output",
                str(prep),
                "--condition",
                label,
                "--seed",
                str(seed),
                "--device",
                device,
            ]
            with (out / f"assessment-{label}-{seed}.log").open("w") as log:
                p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                write_json(
                    out / "status.json",
                    {
                        "stage": "assessment",
                        "condition": label,
                        "seed": seed,
                        "pid": os.getpid(),
                        "worker_pid": p.pid,
                    },
                )
                if p.wait() != 0:
                    raise RuntimeError(f"Assessment failed {label}/{seed}")
    subprocess.run(
        [
            sys.executable,
            str(out / "source/scripts/meta_structure_report.py"),
            "--output",
            str(prep),
        ],
        check=True,
    )


def supervise(out, device):
    cfg, _binding = verify(out)
    try:
        for seed in cfg["outer_seeds"]:
            launch_subprocess(out, "calibrate", device, seed=seed)
        for seed in cfg["outer_seeds"]:
            for condition in cfg["conditions"]:
                launch_subprocess(out, "train", device, condition=condition, seed=seed)
        assessment(out, device)
        write_json(out / "status.json", {"stage": "complete", "pid": os.getpid()})
    except BaseException as exc:
        write_json(
            out / "status.json",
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
    ap.add_argument("mode", choices=["prepare", "calibrate", "train", "supervise"])
    ap.add_argument("--config", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--condition")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    out = a.output.resolve()
    runtime()
    if a.mode == "prepare":
        snapshot(out, read(a.config))
    elif a.mode == "calibrate":
        calibrate(out, a.seed, a.device)
    elif a.mode == "train":
        train(out, a.condition, a.seed, a.device)
    else:
        supervise(out, a.device)


if __name__ == "__main__":
    main()
