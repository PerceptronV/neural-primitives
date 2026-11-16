"""Source-bound matched NLI continuations and a shared-GPU three-worker cohort."""

from __future__ import annotations

import argparse
import ast
import copy
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from language_regularisation.common.provenance import environment, module_hash, seed_for, write_json
from language_regularisation.experiments.io import new_run
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.training.core import BatchSchedule

from . import run
from .data import checksum, learner_arrays, verify
from .hardening import CONDITIONS, evaluate_all
from .model import make_pair, objective, set_temperatures


def read(path):
    return json.loads(Path(path).read_text())


def validate(config):
    if config["updates"] < 0 or config["batch_size"] != 512:
        raise ValueError("Expected nonnegative additional budget and original batch512")
    if config["model"]["program_length"] != 4 or config["model"]["alphabet_size"] != 512:
        raise ValueError("This continuation requires the4x512 model")
    if config["model"]["categorical_state"] != "soft" or not config["model"]["sample_relaxed"]:
        raise ValueError("Training must retain soft Gumbel programmes and states")
    for part in ("producer", "interpreter"):
        if config["annealing"][part]["start"] != 0.5 or config["annealing"][part]["end"] not in (
            0.1,
            0.5,
        ):
            raise ValueError("Temperatures must start at0.5 and end at0.1 or0.5")
    if config["annealing"]["steps"] != 100000 or config["annealing"]["strategy"] != "exponential":
        raise ValueError("Expected exponential annealing over 100000 additional updates")
    if config["model"]["channel"] != "relaxed" or config["model"]["consumer_mode"] != "categorical":
        raise ValueError("Original relaxed categorical architecture required")


def validate_cohort(configs):
    for config in configs:
        validate(config)
    endpoints = {
        (c["annealing"]["producer"]["end"], c["annealing"]["interpreter"]["end"]) for c in configs
    }
    if len(configs) != 3 or endpoints != {(0.1, 0.5), (0.5, 0.1), (0.1, 0.1)}:
        raise ValueError("Expected exactly three continuation quadrants")
    canonical = []
    for config in configs:
        c = copy.deepcopy(config)
        c.pop("experiment", None)
        c["annealing"]["producer"]["end"] = 0.5
        c["annealing"]["interpreter"]["end"] = 0.5
        canonical.append(c)
    if any(c != canonical[0] for c in canonical[1:]):
        raise ValueError("Cohort configurations differ beyond temperature endpoints and labels")
    if configs[0]["updates"] != 100000:
        raise ValueError("Full cohort requires 100000 additional updates")


def load_parent(config, request):
    path = Path(config["parent_state"])
    if checksum(path) != request["parent_sha256"]:
        raise ValueError("Parent recovery changed")
    parent = torch.load(path, map_location="cpu", weights_only=False)
    if parent["update"] != 100000 or parent["runtime_temperatures"] != {
        "producer": 0.5,
        "interpreter": 0.5,
    }:
        raise ValueError("Expected the final100k endpoint0.5 parent")
    if parent["data_manifest_sha256"] != request["data_manifest_sha256"]:
        raise ValueError("Parent corpus differs")
    if parent["model_config"] != asdict(SymbolicConfig(**config["model"])):
        raise ValueError("Model architecture changed")
    for key in (
        "batch_size",
        "learning_rate",
        "gradient_clip",
        "reuse_weight",
        "seed",
        "counts",
        "data_seed",
        "score_normalisation",
        "objective",
        "query_batch_size",
    ):
        if parent["config"][key] != config[key]:
            raise ValueError(f"Unexpected training recipe change: {key}")
    for name, expected in parent["source_hashes"].items():
        if checksum(path.parent / "source" / name) != expected:
            raise ValueError(f"Parent source changed: {name}")
        if name.endswith(".py") and checksum(run.ROOT / name) != expected:
            if name != "experiments/nli_paper_control/run.py":
                raise ValueError(f"Existing scientific source differs from parent: {name}")

            # Later run.py added validation-mode selection. This continuation never
            # calls its training/assessment; all imported persistence helpers and
            # the reference evaluator must remain identical to the parent source.
            def used_definitions(source):
                nodes = ast.parse(source).body
                used = {"snapshot", "atomic_save", "verify_sources", "evaluate"}
                return [
                    ast.dump(node, include_attributes=False)
                    for node in nodes
                    if isinstance(node, (ast.Import, ast.ImportFrom))
                    or isinstance(node, ast.FunctionDef)
                    and node.name in used
                ]

            if used_definitions((path.parent / "source" / name).read_text()) != used_definitions(
                (run.ROOT / name).read_text()
            ):
                raise ValueError("Imported run helpers differ from parent")
    return parent


def restore_state(state, generator, interpreter, optimiser, sampler, device):
    """Restore all numerical optimiser, ordering and random state; no warm-start reset."""
    generator.load_state_dict(state["producer"])
    interpreter.load_state_dict(state["consumer"])
    optimiser.load_state_dict(state["optimiser"])
    sampler.rng.set_state(state["sampler_rng"].cpu())
    sampler.order = state["sampler_order"].cpu()
    sampler.offset = state["sampler_offset"]
    torch.set_rng_state(state["torch_rng"].cpu())
    if str(device).startswith("cuda"):
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])


def train(out, request):
    config = request["config"]
    validate(config)
    run.verify_sources(request["source_hashes"])
    torch.set_num_threads(config["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    data = Path(request["data"])
    verify(data)
    if checksum(data / "manifest.json") != request["data_manifest_sha256"]:
        raise ValueError("Corpus changed")
    parent = load_parent(config, request)
    device = config["device"]
    generator, interpreter = make_pair(SymbolicConfig(**config["model"]), config["annealing"])
    generator.to(device)
    interpreter.to(device)
    parameters = list(generator.parameters()) + list(interpreter.parameters())
    optimiser = torch.optim.Adam(parameters, lr=config["learning_rate"])
    sampler = BatchSchedule(
        sum(config["counts"][k] for k in ["train_fit", "train_outer_query"]),
        config["batch_size"],
        seed_for("nli-paper-task-order", config["seed"]),
    )
    restore_state(parent, generator, interpreter, optimiser, sampler, device)
    if (module_hash(generator), module_hash(interpreter)) != (
        parent["producer_hash"],
        parent["consumer_hash"],
    ):
        raise ValueError("Inherited weights mismatch")
    completed = 0
    trace = []
    seen = parent["seen"].clone()
    training_seconds = 0.0
    validation_seconds = 0.0
    best = {name: -1.0 for name in CONDITIONS}
    if request.get("resume_from"):
        state = torch.load(request["resume_from"], map_location="cpu", weights_only=False)
        if (
            state["config"] != config
            or state["source_hashes"] != request["source_hashes"]
            or state["parent_sha256"] != request["parent_sha256"]
        ):
            raise ValueError("Continuation recovery binding mismatch")
        completed = state["additional_update"]
        if not 0 < completed < config["updates"]:
            raise ValueError("Recovery is not incomplete")
        restore_state(state, generator, interpreter, optimiser, sampler, device)
        trace = state["trace"]
        seen = state["seen"]
        training_seconds = state["training_seconds"]
        validation_seconds = state["validation_seconds"]
        best = state["best"]
    set_temperatures(generator, interpreter, config["annealing"], completed)
    write_json(
        out / "inheritance.json",
        {
            "parent": config["parent_state"],
            "parent_sha256": request["parent_sha256"],
            "parent_update": parent["update"],
            "parent_generator_hash": parent["producer_hash"],
            "parent_interpreter_hash": parent["consumer_hash"],
            "inherited_training_seconds": parent["training_seconds"],
            "inherited_validation_seconds": parent["validation_seconds"],
            "adam_state_inherited": True,
            "sampler_state_inherited": True,
            "rng_state_inherited": True,
            "resumed_additional_update": completed,
        },
    )
    val = learner_arrays(data, "val_id")
    if not completed:
        tick = time.perf_counter()
        initial = evaluate_all(
            generator,
            interpreter,
            val,
            config["query_batch_size"],
            device,
            output=out / "validation-arrays" / "000000",
        )
        validation_seconds += time.perf_counter() - tick
        write_json(out / "initial-validation.json", initial)
        trace.append({"additional_update": 0, "total_update": parent["update"], **initial})
        write_json(out / "validation.json", trace)
    if config["updates"] == 0:
        write_json(
            out / "status.json",
            {
                "status": "complete",
                "pid": os.getpid(),
                "additional_update": 0,
                "baseline_only": True,
                "parent_sha256": request["parent_sha256"],
            },
        )
        return
    fit = learner_arrays(data, "train_fit", device)
    outer = learner_arrays(data, "train_outer_query", device)
    pool = {k: torch.cat((fit[k], outer[k])) for k in ["x", "y"]}
    del fit, outer
    torch.cuda.reset_peak_memory_stats(device)

    def payload(step, metrics):
        return {
            "format": "nli-hardening-continuation-v1",
            "architecture": "nli",
            "config": config,
            "model_config": asdict(SymbolicConfig(**config["model"])),
            "update": parent["update"] + step,
            "additional_update": step,
            "runtime_temperatures": {
                "producer": generator.config.temperature,
                "interpreter": interpreter.config.temperature,
            },
            "producer": generator.state_dict(),
            "consumer": interpreter.state_dict(),
            "producer_hash": module_hash(generator),
            "consumer_hash": module_hash(interpreter),
            "source_hashes": request["source_hashes"],
            "data_manifest_sha256": request["data_manifest_sha256"],
            "parent_sha256": request["parent_sha256"],
            "metrics": metrics,
            "seed": config["seed"],
            "inherited_update": parent["update"],
            "inherited_training_seconds": parent["training_seconds"],
        }

    if not completed:
        baseline = payload(0, initial)
        for name, result in initial["conditions"].items():
            best[name] = result["exact_accuracy"]
            run.atomic_save(baseline, out / f"best-{name}.pt")
    for step in range(completed + 1, config["updates"] + 1):
        temps = set_temperatures(generator, interpreter, config["annealing"], step)
        tick = time.perf_counter()
        indices = sampler.next()
        seen[indices] = True
        index = indices.to(device)
        x = pool["x"][index].long() + 1
        y = pool["y"][index].long() + 1
        generator.train()
        interpreter.train()
        optimiser.zero_grad(set_to_none=True)
        loss, detail = objective(generator, interpreter, x, y, config["reuse_weight"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite objective")
        loss.backward()
        report_now = (
            step == 1 or step % config["progress_interval"] == 0 or step == config["updates"]
        )
        generator_norm = (
            float(
                torch.stack(
                    [
                        p.grad.detach().square().sum()
                        for p in generator.parameters()
                        if p.grad is not None
                    ]
                )
                .sum()
                .sqrt()
            )
            if report_now
            else None
        )
        grad = torch.nn.utils.clip_grad_norm_(
            parameters, config["gradient_clip"], error_if_nonfinite=True
        )
        optimiser.step()
        torch.cuda.synchronize(device)
        training_seconds += time.perf_counter() - tick
        if report_now:
            status = {
                "status": "training",
                "pid": os.getpid(),
                "additional_update": step,
                "total_update": parent["update"] + step,
                "budget": config["updates"],
                "temperatures": temps,
                "loss": float(loss.detach()),
                "nll": float(detail["nll"]),
                "reuse": float(detail["reuse"]),
                "gradient_norm": float(grad),
                "generator_gradient_norm": generator_norm,
                "training_seconds": training_seconds,
                "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            }
            write_json(out / "status.json", status)
            with (out / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(status) + "\n")
            print(json.dumps(status), flush=True)
        if step % config["validation_interval"] == 0 or step == config["updates"]:
            tick = time.perf_counter()
            metrics = evaluate_all(
                generator,
                interpreter,
                val,
                config["query_batch_size"],
                device,
                output=out / "validation-arrays" / f"{step:06d}",
            )
            validation_seconds += time.perf_counter() - tick
            trace.append(
                {"additional_update": step, "total_update": parent["update"] + step, **metrics}
            )
            write_json(out / "validation.json", trace)
            run.verify_sources(request["source_hashes"])
            current = payload(step, metrics)
            for name, result in metrics["conditions"].items():
                if result["exact_accuracy"] > best[name]:
                    best[name] = result["exact_accuracy"]
                    run.atomic_save(current, out / f"best-{name}.pt")
            recovery = {
                **current,
                "optimiser": optimiser.state_dict(),
                "sampler_rng": sampler.rng.get_state(),
                "sampler_order": sampler.order,
                "sampler_offset": sampler.offset,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "seen": seen,
                "trace": trace,
                "best": best,
                "training_seconds": training_seconds,
                "validation_seconds": validation_seconds,
            }
            run.atomic_save(recovery, out / "recovery.pt")
            if step % 10000 == 0 or config.get("preflight_only"):
                run.atomic_save(recovery, out / f"recovery-{step:06d}.pt")
            print(json.dumps({"additional_update": step, "validation": metrics}), flush=True)
    run.atomic_save(current, out / "checkpoint.pt")
    write_json(
        out / "status.json",
        {
            "status": "complete",
            "pid": os.getpid(),
            "additional_update": config["updates"],
            "total_update": parent["update"] + config["updates"],
            "training_seconds": training_seconds,
            "validation_seconds": validation_seconds,
            "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "checkpoint_sha256": checksum(out / "checkpoint.pt"),
            "parent_sha256": request["parent_sha256"],
        },
    )


def process_matches(pid, path, module="experiments.nli_paper_control.continue_hardening"):
    try:
        parts = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    return str(path).encode() in parts and module.encode() in parts


def launch(config_path, data, output, *, preflight=False, cohort=None, resume_from=None):
    config_path = Path(config_path).resolve()
    config = read(config_path)
    validate(config)
    if preflight:
        config.update(updates=20, validation_interval=10, progress_interval=5, preflight_only=True)
    running = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True
    )
    authorised = read(Path(cohort) / "members.json") if cohort else []
    for line in running.splitlines():
        if config["gpu_uuid"] not in line:
            continue
        pid = int(line.split(",")[1].strip())
        if not any(m["pid"] == pid and process_matches(pid, Path(m["output"])) for m in authorised):
            raise RuntimeError("GPU occupied by a process outside this authorised cohort")
    if resume_from:
        old = read(Path(resume_from).parent / "launch.json")
        if process_matches(old["pid"], Path(resume_from).parent):
            raise ValueError("Recovery worker is still alive")
    out = new_run(Path(output).resolve())
    hashes = run.snapshot(out, config_path)
    data = Path(data).resolve()
    request = {
        "config": config,
        "source_hashes": hashes,
        "environment": environment(),
        "data": str(data),
        "data_manifest_sha256": checksum(data / "manifest.json"),
        "parent_sha256": checksum(config["parent_state"]),
        "lock_file": config["gpu_lock_file"],
        "cohort": str(Path(cohort).resolve()) if cohort else None,
        "resume_from": str(Path(resume_from).resolve()) if resume_from else None,
    }
    write_json(out / "request.json", request)
    write_json(out / "config.json", config)
    write_json(out / "status.json", {"status": "launching"})
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=config["gpu_uuid"],
        PYTHONPATH=f"{out / 'source'}:{out / 'source/src'}",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    command = [
        sys.executable,
        "-m",
        "experiments.nli_paper_control.continue_hardening",
        "worker",
        "--output",
        str(out),
    ]
    with (out / "worker.log").open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=out / "source",
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    info = {
        "pid": process.pid,
        "output": str(out),
        "command": command,
        "gpu_uuid": config["gpu_uuid"],
        "launched_unix": time.time(),
    }
    write_json(out / "launch.json", info)
    if cohort:
        write_json(Path(cohort) / "members.json", authorised + [info])
    print(json.dumps(info), flush=True)
    return info


def worker(out):
    out = out.resolve()
    request = read(out / "request.json")
    config = request["config"]
    if (
        read(out / "config.json") != config
        or os.environ.get("CUDA_VISIBLE_DEVICES") != config["gpu_uuid"]
    ):
        raise ValueError("Worker binding mismatch")
    lock = Path(request["lock_file"])
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        with lock.open("a+") as handle:
            mode = fcntl.LOCK_SH if request["cohort"] else fcntl.LOCK_EX
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
            write_json(out / "status.json", {"status": "loading", "pid": os.getpid()})
            train(out, request)
        write_json(out / "exit.json", {"exit_code": 0, "pid": os.getpid()})
    except BaseException as error:
        write_json(out / "failure.json", {"type": type(error).__name__, "message": str(error)})
        write_json(
            out / "status.json", {"status": "failed", "error": repr(error), "pid": os.getpid()}
        )
        write_json(out / "exit.json", {"exit_code": 1, "pid": os.getpid()})
        raise


def campaign(config_paths, data, output, preflight_root):
    paths = [p.resolve() for p in config_paths]
    configs = [read(p) for p in paths]
    validate_cohort(configs)
    # Require successful full-batch preflights of all three branch configurations.
    profiles = []
    for path, config in zip(paths, configs):
        preflight = preflight_root.resolve() / path.stem
        req = read(preflight / "request.json")
        status = read(preflight / "status.json")
        expected = dict(
            config, updates=20, validation_interval=10, progress_interval=5, preflight_only=True
        )
        if (
            req["config"] != expected
            or status["status"] != "complete"
            or read(preflight / "exit.json")["exit_code"] != 0
        ):
            raise ValueError("Preflight mismatch/failure")
        run.verify_sources(req["source_hashes"])
        if req["parent_sha256"] != checksum(config["parent_state"]) or req[
            "data_manifest_sha256"
        ] != checksum(data.resolve() / "manifest.json"):
            raise ValueError("Preflight parent/corpus mismatch")
        if status["checkpoint_sha256"] != checksum(preflight / "checkpoint.pt"):
            raise ValueError("Preflight checkpoint mismatch")
        profiles.append(status["peak_cuda_mib"])
    free = float(
        subprocess.check_output(
            [
                "nvidia-smi",
                "--id=" + configs[0]["gpu_uuid"],
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    )
    if sum(profiles) + 8192 > free:
        raise RuntimeError("Three concurrent preflights exceed free GPU memory plus8GiB reserve")
    out = new_run(output.resolve())
    hashes = run.snapshot(out, paths[0])
    jobs = []
    for path in paths:
        relative = path.relative_to(run.ROOT)
        dest = out / "source" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        hashes[str(relative)] = checksum(path)
        jobs.append({"name": path.stem, "config_path": str(relative)})
    write_json(
        out / "request.json",
        {
            "jobs": jobs,
            "source_hashes": hashes,
            "data": str(data.resolve()),
            "gpu_uuid": configs[0]["gpu_uuid"],
            "lock_file": configs[0]["gpu_lock_file"],
            "preflight_peak_mib": profiles,
            "policy": "Three concurrent workers on one GPU; leave the other GPU free; no automatic restarts",
        },
    )
    write_json(out / "members.json", [])
    env = dict(
        os.environ,
        PYTHONPATH=f"{out / 'source'}:{out / 'source/src'}",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    cmd = [
        sys.executable,
        "-m",
        "experiments.nli_paper_control.continue_hardening",
        "supervise",
        "--output",
        str(out),
    ]
    with (out / "supervisor.log").open("w") as log:
        p = subprocess.Popen(
            cmd,
            cwd=out / "source",
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    write_json(out / "launch.json", {"pid": p.pid, "command": cmd, "launched_unix": time.time()})
    print(json.dumps({"pid": p.pid, "output": str(out)}), flush=True)


def _supervise(out):
    out = out.resolve()
    req = read(out / "request.json")
    run.verify_sources(req["source_hashes"])
    lock = Path(req["lock_file"])
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        running = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True
        )
        if req["gpu_uuid"] in running:
            raise RuntimeError("GPU became occupied before cohort launch")
        fcntl.flock(handle, fcntl.LOCK_SH)
        jobs = []
        for job in req["jobs"]:
            info = launch(run.ROOT / job["config_path"], req["data"], out / job["name"], cohort=out)
            jobs.append({**job, **info, "state": "running"})
        while True:
            for job in jobs:
                child = Path(job["output"])
                if (child / "exit.json").exists():
                    job["state"] = (
                        "complete"
                        if read(child / "exit.json")["exit_code"] == 0
                        and read(child / "status.json")["status"] == "complete"
                        else "failed"
                    )
                elif not process_matches(job["pid"], child):
                    job["state"] = "failed"
                    job["error"] = "Worker absent without terminal record; retain censored work"
            done = all(j["state"] != "running" for j in jobs)
            write_json(
                out / "status.json",
                {
                    "status": (
                        "failed" if any(j["state"] == "failed" for j in jobs) else "complete"
                    )
                    if done
                    else "running",
                    "jobs": jobs,
                    "updated_unix": time.time(),
                    "pid": os.getpid(),
                },
            )
            if done:
                write_json(
                    out / "exit.json", {"exit_code": int(any(j["state"] == "failed" for j in jobs))}
                )
                return
            time.sleep(10)


def supervise(out):
    try:
        _supervise(out)
    except BaseException as error:
        write_json(
            out / "failure.json",
            {
                "type": type(error).__name__,
                "message": str(error),
                "note": "Any launched workers remain recorded in members.json; do not relaunch automatically",
            },
        )
        write_json(
            out / "status.json",
            {
                "status": "failed",
                "pid": os.getpid(),
                "error": repr(error),
                "members": read(out / "members.json"),
            },
        )
        write_json(out / "exit.json", {"exit_code": 1})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["launch", "worker", "campaign", "supervise"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--configs", type=Path, nargs="+")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--preflight-root", type=Path)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    if args.command == "launch":
        launch(
            args.config,
            args.data,
            args.output,
            preflight=args.preflight,
            resume_from=args.resume_from,
        )
    elif args.command == "worker":
        worker(args.output)
    elif args.command == "campaign":
        campaign(args.configs, args.data, args.output, preflight_root=args.preflight_root)
    else:
        supervise(args.output)


if __name__ == "__main__":
    main()
