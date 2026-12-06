"""Source-snapshotted NLI training, exact recovery, and retained final assessment."""
from __future__ import annotations

import argparse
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

import numpy as np
import torch

from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import environment, module_hash, seed_for, write_json
from language_regularisation.experiments.io import new_run
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.training.acquisition import assert_fresh_consumer
from language_regularisation.training.core import BatchSchedule

from .data import checksum, generate, learner_arrays, verify
from .dynamics import DynamicsProbe, gradient_balance, reuse_coefficient
from .model import make_pair, objective, set_temperatures

ROOT = Path(__file__).resolve().parents[2]


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def verify_sources(hashes):
    for name, expected in hashes.items():
        if checksum(ROOT / name) != expected:
            raise ValueError(f"Bound source changed: {name}")


def restore(payload, config, manifest_hash, source_hashes, producer, consumer, optimiser, schedule):
    if payload["config"] != config or payload["data_manifest_sha256"] != manifest_hash:
        raise ValueError("Recovery configuration or corpus mismatch")
    if payload["source_hashes"] != source_hashes:
        raise ValueError("Recovery source mismatch")
    if not 0 < payload["update"] < config["updates"]:
        raise ValueError("Recovery is not an incomplete training state")
    producer.load_state_dict(payload["producer"])
    consumer.load_state_dict(payload["consumer"])
    optimiser.load_state_dict(payload["optimiser"])
    schedule.rng.set_state(payload["sampler_rng"].cpu())
    schedule.order = payload["sampler_order"].cpu()
    schedule.offset = payload["sampler_offset"]
    torch.set_rng_state(payload["torch_rng"].cpu())
    if str(config["device"]).startswith("cuda"):
        torch.cuda.set_rng_state_all([value.cpu() for value in payload["cuda_rng"]])
    set_temperatures(producer, consumer, config.get("annealing"), payload["update"])
    return payload["update"]


@torch.no_grad()
def evaluate(producer, consumer, arrays, batch_size, device, *, condition="identity", output=None, seed=0):
    producer.eval()
    consumer.eval()
    count, correct, all_correct, nll, token_correct = 0, 0, 0, 0., 0
    codes, probabilities, predictions, matches = [], [], [], []
    continuous = producer.config.channel == "continuous"
    if continuous and condition == "hard_code":
        raise ValueError("Argmax symbols are undefined for continuous controls")
    # Derive every code from support only, before any intervention/permutation.
    programs = []
    for start in range(0, len(arrays["x"]), batch_size):
        sx = arrays["x"][start:start + batch_size, :3].to(device).long() + 1
        sy = arrays["y"][start:start + batch_size, :3].to(device).long() + 1
        p = producer(sx, sy)
        programs.append(p.values.cpu())
        if not continuous:
            probabilities.append(p.diagnostics["probabilities"].cpu())
    values = torch.cat(programs)
    probabilities = torch.cat(probabilities) if not continuous else None
    if condition == "no_code":
        values.zero_()
        values[..., 0] = 1
    elif condition == "shuffled":
        values = values[torch.randperm(len(values), generator=torch.Generator().manual_seed(seed))]
    elif condition == "hard_code":
        values = torch.nn.functional.one_hot(values.argmax(-1), values.shape[-1]).to(values)
    elif condition != "identity":
        raise ValueError(condition)
    for start in range(0, len(values), batch_size):
        x = arrays["x"][start:start + batch_size, 3:].to(device).long() + 1
        y = arrays["y"][start:start + batch_size, 3:].to(device).long() + 1
        b, queries, length = x.shape
        v = values[start:start + b].to(device).repeat_interleave(queries, 0)
        p = Program(v, torch.ones(v.shape[:2], dtype=torch.bool, device=device), producer.config.channel)
        logits = consumer(x.reshape(-1, length), p)
        pred = logits.argmax(-1).reshape(b, queries, length)
        exact = pred.eq(y).all(-1)
        correct += int(exact.sum())
        all_correct += int(exact.all(-1).sum())
        token_correct += int(pred.eq(y).sum())
        nll += float(torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.reshape(-1))) * b * queries
        count += b * queries
        if output is not None:
            predictions.append(pred.cpu().numpy().astype(np.uint8))
            matches.append(exact.cpu().numpy())
    report = {"correct": correct, "queries": count, "exact_accuracy": correct / count,
              "episodes": len(values), "all_query_accuracy": all_correct / len(values),
              "token_accuracy": token_correct / (count * 20), "loss": nll / count,
              "condition": condition, "evaluation_sampling": "deterministic; no Gumbel noise"}
    extra = {}
    if continuous:
        report.update(interface="continuous", mean_skip_probability=float(values[..., 0].mean()),
                      mean_coefficient_norm=float(values[..., 1:].norm(dim=-1).mean()),
                      code_ids_are="not applicable: continuous coefficients")
    else:
        codes = values.argmax(-1)
        entropy = -(probabilities * probabilities.clamp_min(1e-38).log2()).sum(-1)
        report.update(distinct_codes=len(torch.unique(codes, dim=0)), symbols_used=torch.unique(codes).tolist(),
                      mean_max_probability=float(probabilities.max(-1).values.mean()),
                      mean_slot_entropy_bits=entropy.mean(0).tolist(),
                      code_ids_are="transmitted symbols" if producer.config.channel == "discrete" or condition in {"no_code", "hard_code"}
                          else "argmax diagnostics of transmitted soft vectors")
        extra.update(codes=codes.numpy(), probabilities=probabilities.numpy())
    if output is not None:
        np.savez_compressed(output, predictions=np.concatenate(predictions), correct=np.concatenate(matches),
                            ordered_episode_indices=np.arange(len(values)), transmitted_values=values.numpy(), **extra)
    return report


def validation_condition(config):
    condition = config.get("validation_condition", "identity")
    if condition not in {"identity", "hard_code"}:
        raise ValueError("Validation must use identity or hard_code")
    return condition


def evaluate_validation(producer, consumer, arrays, config):
    return evaluate(producer, consumer, arrays, config["query_batch_size"], config["device"],
                    condition=validation_condition(config))


def check_corpus_binding(config, manifest):
    expected = config.get("corpus_id")
    observed = manifest.get("corpus_id")
    if expected != observed:
        raise ValueError(f"Corpus identity mismatch: requested {expected!r}, supplied {observed!r}")
    if expected is not None and (manifest["seed"] != config["data_seed"] or manifest["counts"] != config["counts"]):
        raise ValueError("Bound corpus seed or partition sizes mismatch")


def training(config, data, output, request, resume_from=None):
    out, data = Path(output), Path(data)
    device = config["device"]
    torch.set_num_threads(config["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(config["seed"])
    verify_sources(request["source_hashes"])
    manifest = verify(data)
    check_corpus_binding(config, manifest)
    manifest_hash = checksum(data / "manifest.json")
    if manifest_hash != request["data_manifest_sha256"]:
        raise ValueError("Corpus changed after launch")
    model_config = SymbolicConfig(**config["model"])
    producer, consumer = make_pair(model_config, config.get("annealing"))
    producer, consumer = producer.to(device), consumer.to(device)
    assert_fresh_consumer(producer, consumer)
    parameters = list(producer.parameters()) + list(consumer.parameters())
    optimiser = torch.optim.Adam(parameters, lr=config["learning_rate"])
    fit, outer = learner_arrays(data, "train_fit", device), learner_arrays(data, "train_outer_query", device)
    pool = {key: torch.cat((fit[key], outer[key])) for key in ("x", "y")}
    del fit, outer
    val = learner_arrays(data, "val_id")
    size = len(pool["x"])
    schedule = BatchSchedule(size, config["batch_size"], seed_for("nli-paper-task-order", config["seed"]))
    trace, seen, completed, best = [], torch.zeros(size, dtype=torch.bool), 0, -1.
    train_seconds, validation_seconds, diagnostic_seconds = 0., 0., 0.
    initial_hashes = {"producer": module_hash(producer), "consumer": module_hash(consumer)}
    if resume_from:
        previous = torch.load(resume_from, map_location="cpu", weights_only=False)
        completed = restore(previous, config, manifest_hash, request["source_hashes"], producer, consumer, optimiser, schedule)
        seen, trace, best = previous["seen"], previous["trace"], previous["best_score"]
        train_seconds, validation_seconds = previous["training_seconds"], previous["validation_seconds"]
        diagnostic_seconds = previous.get("diagnostic_seconds", 0.)
        write_json(out / "recovery-inheritance.json", {"parent": str(resume_from), "sha256": checksum(resume_from),
            "restored_update": completed, "inherited_training_seconds": train_seconds,
            "inherited_validation_seconds": validation_seconds})
    write_json(out / "initialisation.json", {"fresh_hashes": initial_hashes, "resume_from": str(resume_from) if resume_from else None,
        "parameters": sum(p.numel() for p in parameters), "model_config": asdict(model_config), "environment": environment()})
    if not completed:
        tick = time.perf_counter()
        metrics = evaluate_validation(producer, consumer, val, config)
        validation_seconds += time.perf_counter() - tick
        write_json(out / "initial-validation.json", metrics)
    probe = None
    if config.get("dynamics_probe"):
        probe_config = config["dynamics_probe"]
        fit_count = manifest["counts"]["train_fit"]
        probe = DynamicsProbe({key: value[:fit_count] for key, value in pool.items()},
                              probe_config, out / "dynamics", device=device)
        tick = time.perf_counter()
        probe.observe(producer, consumer, completed)
        diagnostic_seconds += time.perf_counter() - tick
    start = time.perf_counter()
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(completed + 1, config["updates"] + 1):
        current_temperatures = set_temperatures(producer, consumer, config.get("annealing"), step)
        tick = time.perf_counter()
        indices = schedule.next()
        seen[indices] = True
        index = indices.to(device)
        x, y = pool["x"][index].long() + 1, pool["y"][index].long() + 1
        producer.train()
        consumer.train()
        optimiser.zero_grad(set_to_none=True)
        weight = reuse_coefficient(config, step)
        gradient_diagnostic = bool(config.get("gradient_diagnostic_interval")) and (
            step == 1 or step % config["gradient_diagnostic_interval"] == 0)
        loss, detail = objective(producer, consumer, x, y, weight,
                                 return_components=gradient_diagnostic)
        balance = gradient_balance(detail["nll_graph"], detail["reuse_graph"],
                                   producer, weight) if gradient_diagnostic else {}
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite objective")
        loss.backward()
        producer_norm = None
        if step % config["progress_interval"] == 0 or step == 1:
            producer_norm = float(torch.stack([p.grad.detach().square().sum() for p in producer.parameters() if p.grad is not None]).sum().sqrt())
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, config["gradient_clip"], error_if_nonfinite=True)
        optimiser.step()
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        train_seconds += time.perf_counter() - tick
        if step % config["progress_interval"] == 0 or step == 1 or step == config["updates"]:
            progress = {"status": "training", "pid": os.getpid(), "update": step, "budget": config["updates"],
                        "temperatures": current_temperatures, "loss": float(loss.detach()), "nll": float(detail["nll"]), "reuse": float(detail["reuse"]),
                        "reuse_weight": weight, "weighted_reuse": weight * float(detail["reuse"]),
                        **balance,
                        "gradient_norm": float(gradient_norm), "producer_gradient_norm": producer_norm,
                        "diagnostic_seconds": diagnostic_seconds,
                        "training_seconds": train_seconds, "invocation_seconds": time.perf_counter() - start,
                        "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20 if str(device).startswith("cuda") else None}
            write_json(out / "status.json", progress)
            with (out / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(progress) + "\n")
            print(json.dumps(progress), flush=True)
        if step % config["validation_interval"] == 0 or step == config["updates"]:
            tick = time.perf_counter()
            metrics = evaluate_validation(producer, consumer, val, config)
            if config.get("secondary_validation_condition"):
                metrics["secondary"] = evaluate(producer, consumer, val,
                    config["query_batch_size"], device,
                    condition=config["secondary_validation_condition"])
            validation_seconds += time.perf_counter() - tick
            if probe is not None:
                tick = time.perf_counter()
                probe.observe(producer, consumer, step)
                diagnostic_seconds += time.perf_counter() - tick
            trace.append({"update": step, "temperatures": current_temperatures,
                          "reuse_weight": weight, **metrics})
            write_json(out / "validation.json", trace)
            verify_sources(request["source_hashes"])
            payload = {"format": "nli-paper-control-v1", "architecture": "nli", "config": config,
                "model_config": asdict(model_config), "runtime_temperatures": current_temperatures, "update": step, "producer": producer.state_dict(),
                "consumer": consumer.state_dict(), "producer_hash": module_hash(producer),
                "consumer_hash": module_hash(consumer), "source_hashes": request["source_hashes"],
                "data_manifest_sha256": manifest_hash, "metrics": metrics, "seed": config["seed"]}
            improved = metrics["exact_accuracy"] > best
            if improved:
                best = metrics["exact_accuracy"]
                atomic_save(payload, out / "best-id-diagnostic.pt")
            recovery = {**payload, "optimiser": optimiser.state_dict(), "sampler_rng": schedule.rng.get_state(),
                "sampler_order": schedule.order, "sampler_offset": schedule.offset, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else [],
                "seen": seen, "trace": trace, "best_score": best, "training_seconds": train_seconds,
                "validation_seconds": validation_seconds, "diagnostic_seconds": diagnostic_seconds}
            atomic_save(recovery, out / "recovery.pt")
            if improved and config.get("save_best_recovery"):
                atomic_save(recovery, out / "best-recovery.pt")
            if step % config.get("checkpoint_interval", 10000) == 0 or config.get("preflight_only"):
                atomic_save(recovery, out / f"recovery-{step:06d}.pt")
            print(json.dumps({"validation": trace[-1]}), flush=True)
    atomic_save(payload, out / "checkpoint.pt")
    costs = {"updates": config["updates"], "specifications_seen": config["updates"] * config["batch_size"],
        "prediction_pairs_seen": config["updates"] * config["batch_size"] * 4,
        "distinct_training_specifications": int(seen.sum()), "training_seconds": train_seconds,
        "diagnostic_seconds": diagnostic_seconds,
        "validation_seconds": validation_seconds, "source_data_counts": manifest["counts"],
        "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20 if str(device).startswith("cuda") else None,
        "flops": None, "flops_note": "Not measured; no compute-matched comparison claim"}
    write_json(out / "training.json", {"costs": costs, "trace": trace, "selection": "fixed final update"})
    write_json(out / "status.json", {"status": "evaluating", "pid": os.getpid(), **costs})
    final_assessment(producer, consumer, data, out, config)
    verify_sources(request["source_hashes"])
    write_json(out / "status.json", {"status": "complete", "pid": os.getpid(), **costs,
        "checkpoint_sha256": checksum(out / "checkpoint.pt")})


def final_assessment(producer, consumer, data, out, config):
    from collections import Counter, defaultdict

    from language_regularisation.analysis.figures import save_figure, use_headless

    directory = new_run(out / "assessment")
    frozen = (module_hash(producer), module_hash(consumer))
    results = {}
    primary = validation_condition(config)
    catalogue = json.loads((data / "functions.evaluator.json").read_text())
    # Interpretation uses development only and is saved before final-set inference.
    atlas = []
    for partition in ("val_id", "test_id", "test_ood"):
        arrays = learner_arrays(data, partition)
        results[partition] = {}
        conditions = ("identity", "no_code", "shuffled", "hard_code") if config.get("annealing") or primary == "hard_code" else ("identity", "no_code", "shuffled")
        if producer.config.channel == "continuous":
            conditions = ("identity", "no_code", "shuffled")
        for condition in conditions:
            destination = directory / f"{partition}-{condition}.npz"
            metrics = evaluate(producer, consumer, arrays, config["query_batch_size"], config["device"],
                               condition=condition, output=destination, seed=seed_for("nli-evaluation", config["seed"]))
            results[partition][condition] = metrics
        np.savez_compressed(directory / f"{partition}-evidence.npz",
                            x=arrays["x"].numpy(), y=arrays["y"].numpy())
        if partition == "val_id" and producer.config.channel != "continuous":
            labels = np.load(data / "val_id.evaluator.npy")
            native = np.load(directory / f"val_id-{primary}.npz")
            groups = defaultdict(list)
            for i, label in enumerate(labels):
                groups["+".join(catalogue[int(label)]["witness"])].append(i)
            for operation, indices in sorted(groups.items()):
                frequencies = Counter(map(tuple, native["codes"][indices].tolist()))
                modal, count = frequencies.most_common(1)[0]
                atlas.append({"operation": operation, "episodes": len(indices), "modal_fraction": count / len(indices),
                    "condition": primary,
                    "code_ids_are": "argmax diagnostics" if config.get("annealing") and primary == "identity" else "transmitted symbols",
                    "distinct_codes": len(frequencies), "exact_accuracy": float(native["correct"][indices].mean()),
                    **{f"slot_{j}": int(symbol) for j, symbol in enumerate(modal)}})
            write_json(directory / "frozen-development-atlas.json", atlas)
        write_json(directory / "summary.json", {"scores": results, "seed": config["seed"], "primary_condition": primary,
            "selection": "fixed final update", "limitations": "Single development seed, no search or acquisition; finite exact counts, no cross-seed uncertainty"})
    if (module_hash(producer), module_hash(consumer)) != frozen:
        raise RuntimeError("Assessment changed model values")
    plt = use_headless()
    if atlas:
        fig, ax = plt.subplots(figsize=(8, 9))
        matrix = np.array([[row[f"slot_{j}"] for j in range(producer.config.program_length)] for row in atlas])
        ax.imshow(matrix, aspect="auto", cmap="tab20", vmin=0, vmax=producer.config.alphabet_size - 1)
        for i, row in enumerate(matrix):
            for j, symbol in enumerate(row):
                ax.text(j, i, str(symbol), ha="center", va="center", bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
        ax.set_yticks(range(len(atlas)), [f'{r["operation"]}: exact {r["exact_accuracy"]:.1%}; modal {r["modal_fraction"]:.1%}' for r in atlas])
        ax.set_xticks(range(producer.config.program_length), [f"Slot {j + 1}" for j in range(producer.config.program_length)])
        ax.grid(False)
        fig.tight_layout()
        save_figure(fig, directory / "code-atlas", title="NLI categorical interpreter: modal program symbols", data=atlas)
        fig.savefig(directory / "code-atlas.png", bbox_inches="tight", dpi=160)
        plt.close(fig)
    trace = json.loads((out / "validation.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, key in zip(axes, ("exact_accuracy", "loss")):
        ax.plot([r["update"] for r in trace], [r[key] for r in trace])
        ax.set_xlabel("Updates")
        ax.set_ylabel(key.replace("_", " "))
    save_figure(fig, directory / "learning-curve", title="NLI paper-budget development learning", data=trace, close=True)
    # Independently read back integer arrays: compare all20 outputs with the original raw lists.
    audit = {}
    for partition, conditions in results.items():
        expected = np.load(directory / f"{partition}-evidence.npz")["y"][:, 3:].astype(np.int16) + 1
        audit[partition] = {}
        for condition, metrics in conditions.items():
            payload = np.load(directory / f"{partition}-{condition}.npz")
            correct = np.all(payload["predictions"] == expected, axis=-1)
            if not np.array_equal(correct, payload["correct"]) or int(correct.sum()) != metrics["correct"]:
                raise RuntimeError("Independent output audit disagrees")
            if not np.array_equal(payload["ordered_episode_indices"], np.arange(len(expected))):
                raise RuntimeError("Incomplete/reordered episode identities")
            audit[partition][condition] = {"correct": int(correct.sum()), "queries": int(correct.size)}
    write_json(directory / "verification.json", {"model_hashes_unchanged": True, "independent_numpy_readback": audit,
        "files": {path.name: checksum(path) for path in sorted(directory.glob("*.npz"))}})


def snapshot(out, config_path):
    files = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "experiments/nli_paper_control").glob("*.py"))
    files += [config_path, ROOT / "uv.lock"]
    hashes = {}
    for path in files:
        relative = path.resolve().relative_to(ROOT)
        destination = out / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        hashes[str(relative)] = checksum(path)
    return hashes


def launch(config_path, data, output, *, preflight=False, resume_from=None):
    config_path, data = Path(config_path).resolve(), Path(data).resolve()
    config = json.loads(config_path.read_text())
    check_corpus_binding(config, json.loads((data / "manifest.json").read_text()))
    validation_condition(config)
    reuse_coefficient(config, 0)
    if preflight:
        config.update(updates=20, validation_interval=10, progress_interval=5, preflight_only=True)
    # Do not contend with an existing process on the specifically authorised GPU.
    running = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    if any(config["gpu_uuid"] in line for line in running.splitlines()):
        raise RuntimeError("The requested GPU already has a compute process; no launch")
    if resume_from:
        resume_from = Path(resume_from).resolve()
        old_launch = resume_from.parent / "launch.json"
        if old_launch.exists():
            old_pid = json.loads(old_launch.read_text())["pid"]
            command = Path(f"/proc/{old_pid}/cmdline")
            if command.exists() and str(resume_from.parent).encode() in command.read_bytes():
                raise RuntimeError("Parent worker is still alive")
    out = new_run(Path(output).resolve())
    hashes = snapshot(out, config_path)
    write_json(out / "config.json", config)
    request = {"config": config, "source_hashes": hashes, "environment": environment(),
               "data": str(data), "data_manifest_sha256": checksum(data / "manifest.json"),
               "resume_from": str(resume_from) if resume_from else None,
               "lock_file": str(ROOT / "runs" / f'.nli-{config["gpu_uuid"]}.lock')}
    write_json(out / "request.json", request)
    write_json(out / "status.json", {"status": "launching"})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=config["gpu_uuid"], PYTHONPATH=f'{out / "source"}:{out / "source/src"}',
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, "-m", "experiments.nli_paper_control.run", "worker", "--output", str(out)]
    with (out / "worker.log").open("w") as log:
        process = subprocess.Popen(command, cwd=out / "source", env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    info = {"pid": process.pid, "command": command, "output": str(out), "gpu_uuid": config["gpu_uuid"],
            "launched_unix": time.time()}
    write_json(out / "launch.json", info)
    print(json.dumps(info, indent=2))


def worker(out):
    out = Path(out).resolve()
    request = json.loads((out / "request.json").read_text())
    config = request["config"]
    if json.loads((out / "config.json").read_text()) != config:
        raise ValueError("Effective configuration changed after launch")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["gpu_uuid"]:
        raise ValueError("Worker is not restricted to its authorised GPU")
    lock_path = Path(request["lock_file"])
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(out / "status.json", {"status": "loading", "pid": os.getpid()})
        try:
            training(config, request["data"], out, request, request.get("resume_from"))
            if config.get("post_training_search"):
                from .search_run import after_training
                after_training(out, request)
            write_json(out / "exit.json", {"exit_code": 0, "pid": os.getpid()})
        except BaseException as error:
            write_json(out / "failure.json", {"type": type(error).__name__, "message": str(error)})
            write_json(out / "status.json", {"status": "failed", "pid": os.getpid(), "error": repr(error)})
            write_json(out / "exit.json", {"exit_code": 1, "pid": os.getpid()})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["generate", "launch", "worker"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.output)
    elif args.command == "generate":
        config = json.loads(args.config.read_text())
        if config.get("corpus_id") is not None:
            raise ValueError("This generator creates the historical single-operation corpus. "
                             "For the composed corpus use python -m scripts.nli_composed_dataset --output DIR.")
        counts = copy.deepcopy(config["counts"])
        if args.preflight:
            counts = {"train_fit": 512, "train_outer_query": 64, "val_id": 64, "test_id": 64, "test_ood": 64}
        generate(args.output, counts, config["data_seed"])
    else:
        launch(args.config, args.data, args.output, preflight=args.preflight, resume_from=args.resume_from)


if __name__ == "__main__":
    main()
