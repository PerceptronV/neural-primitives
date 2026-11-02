"""Source-bound exploratory COMPOSE joint training; no acquisition or robotics changes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch

from language_regularisation.common.provenance import environment, module_hash, seed_for, write_json
from language_regularisation.data.manifests import generate_manifest
from language_regularisation.data.sequence.generator import SequenceSource
from language_regularisation.experiments.io import load_records, new_run
from language_regularisation.models.symbolic import SymbolicConfig, make_consumer, make_producer
from language_regularisation.training.acquisition import assert_fresh_consumer, evaluate
from language_regularisation.training.core import BatchSchedule, SymbolicAdapter

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(out, config_path):
    files = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__), config_path, ROOT / "uv.lock"]
    hashes = {}
    for path in files:
        relative = path.resolve().relative_to(ROOT)
        destination = out / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        hashes[str(relative)] = sha(path)
    write_json(out / "source-hashes.json", hashes)
    return hashes


def train(config, config_path, data, output):
    out = new_run(output)
    start = time.perf_counter()
    hashes = snapshot(out, config_path)
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    torch.set_float32_matmul_precision("highest")
    device = config["device"]
    model_config = SymbolicConfig(**config["model"])
    producer = make_producer("nli", model_config).to(device)
    consumer = make_consumer(model_config).to(device)
    assert_fresh_consumer(producer, consumer)
    manifest_sha = sha(data / "manifest.json")
    write_json(out / "request.json", {
        "config": config, "environment": environment(), "pid": os.getpid(),
        "data": str(data.resolve()), "manifest_sha256": manifest_sha,
        "producer_initial_hash": module_hash(producer),
        "consumer_initial_hash": module_hash(consumer), "source_hashes": hashes,
    })
    write_json(out / "status.json", {"status": "loading", "pid": os.getpid()})
    try:
        fit, outer, val = [load_records(data, p, config["support_count"])
                           for p in ("train_fit", "train_outer_query", "val_id")]
        if set(fit.example_ids) & set(val.example_ids) or set(outer.example_ids) & set(val.example_ids):
            raise ValueError("Training/validation labelled-example overlap")
        # Only the four learner tensors cross this boundary; evaluator identities stay on CPU.
        tensors = {key: torch.cat((fit.tensors[key], outer.tensors[key])).to(device)
                   for key in fit.tensors}
        size = len(fit) + len(outer)
        schedule = BatchSchedule(size, config["batch_size"], seed_for("task-order", config["seed"]))
        adapter = SymbolicAdapter(model_config.pad_id)
        parameters = list(producer.parameters()) + list(consumer.parameters())
        optimiser = torch.optim.Adam(parameters, lr=config["learning_rate"])
        trace, best, best_step = [], -1., None
        seen = torch.zeros(size, dtype=torch.bool)
        train_seconds, validation_seconds = 0., 0.
        initial_metrics = evaluate(producer, consumer, adapter, val,
                                   config["query_batch_size"], device)
        write_json(out / "initial-validation.json", initial_metrics)
        torch.cuda.reset_peak_memory_stats(device)
        for step in range(1, config["updates"] + 1):
            tick = time.perf_counter()
            indices = schedule.next()
            seen[indices] = True
            indices = indices.to(device)
            batch = {key: value[indices] for key, value in tensors.items()}
            producer.train()
            consumer.train()
            optimiser.zero_grad(set_to_none=True)
            program = adapter.produce(producer, batch)
            prediction = adapter.predict(consumer, batch, program)
            loss = adapter.loss(prediction, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, config["gradient_clip"],
                                                  error_if_nonfinite=True)
            optimiser.step()
            torch.cuda.synchronize(device)
            train_seconds += time.perf_counter() - tick
            if step % config["progress_interval"] == 0 or step == 1 or step == config["updates"]:
                progress = {"status": "training", "pid": os.getpid(), "update": step,
                            "budget": config["updates"], "loss": float(loss.detach()),
                            "gradient_norm": float(norm), "training_seconds": train_seconds,
                            "elapsed_seconds": time.perf_counter() - start,
                            "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20}
                write_json(out / "status.json", progress)
                with (out / "progress.jsonl").open("a") as stream:
                    stream.write(json.dumps(progress) + "\n")
                print(json.dumps(progress), flush=True)
            if step % config["validation_interval"] == 0 or step == config["updates"]:
                tick = time.perf_counter()
                metrics = evaluate(producer, consumer, adapter, val,
                                   config["query_batch_size"], device)
                validation_seconds += time.perf_counter() - tick
                trace.append({"update": step, **metrics})
                write_json(out / "validation.json", trace)
                payload = {"format_version": 1, "architecture": "nli", "regime": "joint",
                           "model_config": asdict(model_config), "config": config,
                           "producer": producer.state_dict(), "consumer": consumer.state_dict(),
                           "producer_hash": module_hash(producer), "consumer_hash": module_hash(consumer),
                           "data_manifest_sha256": manifest_sha, "source_hashes": hashes,
                           "support_count": config["support_count"], "diagnostic": True,
                           "seed": config["seed"], "update": step, "metrics": metrics}
                if metrics["exact_accuracy"] > best:
                    best, best_step = metrics["exact_accuracy"], step
                    torch.save(payload, out / "checkpoint.tmp")
                    (out / "checkpoint.tmp").replace(out / "checkpoint.pt")
                if step == config["updates"]:
                    torch.save(payload, out / "final-checkpoint.pt")
                recovery = {**payload, "optimiser": optimiser.state_dict(),
                            "sampler_rng": schedule.rng.get_state(), "sampler_order": schedule.order,
                            "sampler_offset": schedule.offset, "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all(), "seen": seen,
                            "training_seconds": train_seconds, "validation_seconds": validation_seconds,
                            "best_score": best, "best_step": best_step}
                torch.save(recovery, out / "recovery.tmp")
                (out / "recovery.tmp").replace(out / "recovery.pt")
                print(json.dumps({"validation": trace[-1], "selected_update": best_step}), flush=True)
        if any(sha(ROOT / path) != digest for path, digest in hashes.items()):
            raise RuntimeError("Source changed during training")
        costs = {"updates": config["updates"], "examples_seen": config["updates"] * config["batch_size"],
                 "distinct_query_labels": len({(fit.example_ids + outer.example_ids)[i]
                                               for i in seen.nonzero().flatten().tolist()}),
                 "training_seconds": train_seconds, "validation_seconds": validation_seconds,
                 "elapsed_seconds": time.perf_counter() - start,
                 "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                 "flops": None, "flops_note": "Not measured; no compute-matching claim"}
        write_json(out / "training.json", {"config": config, "trace": trace, "costs": costs,
                                          "selection": config["selection"], "selected_update": best_step})
        write_json(out / "status.json", {"status": "complete", "pid": os.getpid(), **costs,
                                        "selected_update": best_step,
                                        "checkpoint_sha256": sha(out / "checkpoint.pt")})
    except BaseException as error:
        write_json(out / "failure.json", {"type": type(error).__name__, "message": str(error),
                                          "elapsed_seconds": time.perf_counter() - start})
        write_json(out / "status.json", {"status": "failed", "pid": os.getpid(), "error": repr(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["generate", "train"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.command == "generate":
        generate_manifest(SequenceSource("COMPOSE"), args.output, counts=config["counts"],
                          shard=config["data_shard"], diagnostic=True)
    else:
        if args.preflight:
            config = {**config, "updates": 20, "validation_interval": 20, "progress_interval": 10,
                      "preflight_only": True}
        train(config, args.config.resolve(), args.data, args.output)


if __name__ == "__main__":
    main()
