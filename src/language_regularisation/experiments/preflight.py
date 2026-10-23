"""Bounded, isolated measurement of one exact higher-order acquisition update."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def preflight_configuration(config):
    if config.get("regime") != "acquisition":
        raise ValueError("Resource preflight measures the acquisition objective")
    effective = copy.deepcopy(config)
    effective["outer_iterations"] = 1
    return effective


def _tree_rss_mib(pid):
    result = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,rss="], check=True, capture_output=True, text=True
    )
    rows = [tuple(map(int, line.split())) for line in result.stdout.splitlines() if line.strip()]
    descendants = {pid}
    while True:
        expanded = descendants | {p for p, parent, _ in rows if parent in descendants}
        if expanded == descendants:
            break
        descendants = expanded
    return sum(rss for p, _, rss in rows if p in descendants) / 1024


def _stop(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
    except ProcessLookupError:
        process.wait(timeout=5)


def bounded_process(
    command, output, *, memory_mib=4096, wall_seconds=120, poll_seconds=0.1, env=None
):
    """Monitor summed process-tree RSS; limits are sampled, not address-space caps."""
    if memory_mib <= 0 or wall_seconds <= 0 or not 0 < poll_seconds <= 1:
        raise ValueError(
            "Positive bounds and a polling interval no longer than one second required"
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    peak = 0.0
    status = "running"
    monitor_error = None
    with (output / "stdout.log").open("w") as stdout, (output / "stderr.log").open("w") as stderr:
        process = subprocess.Popen(
            command, stdout=stdout, stderr=stderr, env=env, start_new_session=True
        )
        try:
            with (output / "samples.jsonl").open("w") as samples:
                while process.poll() is None:
                    current = _tree_rss_mib(process.pid)
                    peak = max(peak, current)
                    elapsed = time.perf_counter() - start
                    samples.write(
                        json.dumps({"elapsed_seconds": elapsed, "rss_mib": current}) + "\n"
                    )
                    samples.flush()
                    if current > memory_mib:
                        status = "memory_limit"
                        break
                    if elapsed > wall_seconds:
                        status = "wall_limit"
                        break
                    time.sleep(min(poll_seconds, max(0.001, wall_seconds - elapsed)))
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            status = "monitor_failed"
            monitor_error = repr(exc)
        finally:
            _stop(process)
    if status == "running":
        status = "complete" if process.returncode == 0 else "failed"
    result = {
        "status": status,
        "returncode": process.returncode,
        "pid": process.pid,
        "peak_rss_mib": peak,
        "elapsed_seconds": time.perf_counter() - start,
        "memory_limit_mib": memory_mib,
        "wall_limit_seconds": wall_seconds,
        "poll_seconds": poll_seconds,
        "monitor_error": monitor_error,
        "memory_basis": "sampled summed process-tree RSS from ps; host RAM, excludes device allocations",
        "limit_semantics": "terminate then kill on observed limit; polling can overshoot",
    }
    (output / "resource.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def resource_preflight(
    config, data_dir, output, *, memory_mib=4096, wall_seconds=120, poll_seconds=0.1, threads=1
):
    effective = preflight_configuration(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    request = {
        "config": effective,
        "data_dir": str(Path(data_dir).resolve()),
        "threads": threads,
        "sequential_backward": True,
        "selection": False,
        "requested_outer_iterations": config.get("outer_iterations", 2000),
    }
    package = Path(__file__).resolve().parents[1]
    request["source_file_sha256"] = {
        str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.rglob("*.py"))
        if "__pycache__" not in path.parts
    }
    request_path = output / "request.json"
    request_path.write_text(json.dumps(request, indent=2) + "\n")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    result = bounded_process(
        [sys.executable, "-m", __name__, "--worker", str(request_path.resolve())],
        output / "process",
        memory_mib=memory_mib,
        wall_seconds=wall_seconds,
        poll_seconds=poll_seconds,
        env=env,
    )
    result.update(
        outer_iterations=1,
        sequential_backward=True,
        selection=False,
        request_sha256=hashlib.sha256(request_path.read_bytes()).hexdigest(),
    )
    worker_result = output / "worker.json"
    if worker_result.exists():
        result["objective"] = json.loads(worker_result.read_text())
    (output / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _worker(request_path):
    from dataclasses import asdict

    import torch

    from language_regularisation.common.provenance import (
        environment,
        module_hash,
        seed_for,
        write_json,
    )
    from language_regularisation.models.symbolic import SymbolicConfig, make_consumer, make_producer
    from language_regularisation.training.core import SymbolicAdapter, TrainConfig
    from language_regularisation.training.meta import meta_objective

    from .io import load_records, read_manifest

    request_path = Path(request_path)
    request = json.loads(request_path.read_text())
    config, data_dir = request["config"], Path(request["data_dir"])
    torch.set_num_threads(request["threads"])
    settings = TrainConfig(**config["training"])
    model = SymbolicConfig(**config["model"])
    objective = config.get("objective", "task_only")
    if model.neo_quantizer != "categorical":
        raise ValueError("VQ is restricted to original-objective controls")
    if objective == "task_only" and model.grounding_weight:
        raise ValueError("Nonzero grounding requires an explicit auxiliary objective")
    if objective == "grouped_with_grounding" and config["architecture"] != "neo":
        raise ValueError("State grounding requires NEO")
    manifest = read_manifest(data_dir)
    diagnostic = bool(config.get("diagnostic", False))
    if manifest["diagnostic"] and not diagnostic:
        raise ValueError("Diagnostic datasets require an explicitly diagnostic configuration")
    limit = config.get("episode_limit")
    if limit is not None and not diagnostic:
        raise ValueError("Episode limits are diagnostic only")
    manifest_hash = hashlib.sha256((data_dir / "manifest.json").read_bytes()).hexdigest()
    support_count = config.get("support_count", 1)
    seed = int(config.get("seed", 0))
    torch.manual_seed(seed)
    producer = make_producer(config["architecture"], model).to(settings.device)
    if config.get("warm_start"):
        saved = torch.load(config["warm_start"], map_location=settings.device, weights_only=False)
        if saved["architecture"] != config["architecture"] or saved["model_config"] != asdict(
            model
        ):
            raise ValueError("Warm-start architecture differs from preflight")
        if saved["data_manifest_sha256"] != manifest_hash:
            raise ValueError("Warm-start scene declaration differs")
        if saved.get("diagnostic", True) and not diagnostic:
            raise ValueError("Diagnostic warm start cannot enter confirmatory preflight")
        if (
            saved.get("support_count", saved.get("config", {}).get("support_count", 1))
            != support_count
        ):
            raise ValueError("Warm-start evidence protocol differs")
        producer.load_state_dict(saved["producer"])
        if module_hash(producer) != saved["producer_hash"]:
            raise ValueError("Warm-start producer hash mismatch")
    fit = load_records(data_dir, "train_fit", support_count, limit)
    outer = load_records(data_dir, "train_outer_query", support_count, limit)
    query_rng = torch.Generator().manual_seed(seed_for("outer-query", seed, 0))
    selected = torch.randperm(len(outer), generator=query_rng)[
        : min(config.get("outer_query_records", 128), len(outer))
    ]
    query = outer.subset(selected)
    learners = config.get("outer_learners", 4)
    seeds = tuple(seed_for("outer-learner", seed, 0, i) for i in range(learners))
    optimiser = torch.optim.Adam(producer.parameters(), lr=config.get("producer_lr", 2e-4))
    optimiser.zero_grad(set_to_none=True)
    before = module_hash(producer)
    write_json(
        request_path.parent / "worker_start.json",
        {
            "environment": environment(),
            "model_config": asdict(model),
            "training_config": asdict(settings),
            "data_manifest_sha256": manifest_hash,
            "producer_hash": before,
            "fit_records": len(fit),
            "outer_query_records": len(query),
            "learner_seeds": seeds,
        },
    )
    objective, record = meta_objective(
        producer,
        lambda: make_consumer(model),
        SymbolicAdapter(model.pad_id, objective=objective),
        fit,
        query,
        settings,
        seeds=seeds,
        backward=True,
    )
    if settings.gradient_clip:
        torch.nn.utils.clip_grad_norm_(producer.parameters(), settings.gradient_clip)
    optimiser.step()
    write_json(
        request_path.parent / "worker.json",
        {
            "outer_loss": float(objective.detach()),
            "record": record,
            "producer_hash_before": before,
            "producer_hash_after": module_hash(producer),
            "data_manifest_sha256": manifest_hash,
            "checkpoint_selection_run": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    _worker(parser.parse_args().worker)
