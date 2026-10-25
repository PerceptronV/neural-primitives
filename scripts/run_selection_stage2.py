"""Frozen four-slot development acquisition with independently initialised decoders."""

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.model import SelectionAdapter
from experiments.object_selection.run import ROOT, factory, producer, request, status
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.acquisition import acquire, fresh_consumer
from language_regularisation.training.core import TrainConfig


def checkpoint_steps(updates, baseline):
    ages = {str(percent): round(updates * percent / 100) for percent in range(0, 101, 10)}
    return sorted(set(baseline) | set(ages.values())), ages


def measure(output, p, model_config, data, cfg, consumer_seed, device, binding):
    if data["train_fit"].partition != "train_fit" or data["val_id"].partition != "val_id":
        raise ValueError("Stage 2 development requires train-fit and ID-validation only")
    actual_seed = seed_for("selection-evaluation-consumer", cfg["generator_seed"], consumer_seed)
    make = factory("learned", model_config)
    expected_initial = module_hash(fresh_consumer(make, actual_seed, device))
    source_hash = module_hash(p)
    steps, ages = checkpoint_steps(cfg["acquisition_updates"], cfg["acquisition_checkpoints"])
    write_json(output / "evaluation-records.json", list(data["val_id"].record_ids))
    write_json(output / "snapshot-ages.json", ages)

    class RecordingAdapter(SelectionAdapter):
        def __init__(self):
            super().__init__("learned")
            self.predictions, self.targets = [], []

        def metrics(self, prediction, batch):
            self.predictions.append(prediction.argmax(-1).detach().cpu().numpy())
            self.targets.append(batch["target"].detach().cpu().numpy())
            return super().metrics(prediction, batch)

    adapter = RecordingAdapter()
    snapshot_hashes = {}

    def retain(step, encoder, decoder):
        predicted = np.concatenate(adapter.predictions)
        targets = np.concatenate(adapter.targets)
        assert np.array_equal(targets, data["val_id"].target.cpu().numpy())
        assert len(predicted) == len(data["val_id"])
        assert module_hash(encoder) == source_hash
        assert all(v.grad is None for v in encoder.parameters())
        decoder_hash = module_hash(decoder)
        if step == 0:
            assert decoder_hash == expected_initial
        np.savez_compressed(
            output / f"step-{step}-trials.npz",
            predicted=predicted,
            target=targets,
            correct=predicted == targets,
        )
        adapter.predictions.clear()
        adapter.targets.clear()
        path = output / f"decoder-step-{step}.pt"
        torch.save(
            {
                "consumer": decoder.state_dict(),
                "consumer_hash": decoder_hash,
                "producer_hash": source_hash,
                "updates": step,
                "consumer_seed": consumer_seed,
                "actual_consumer_seed": actual_seed,
                "model_config": model_config,
                "binding": binding,
                "purpose": "Frozen decoder snapshot; no optimiser state; not resumable",
            },
            path,
        )
        snapshot_hashes[str(step)] = digest(path)
        write_json(output / "snapshot-hashes.json", snapshot_hashes)
        status(
            output,
            "acquisition",
            update=step,
            total=cfg["acquisition_updates"],
            id_correct=int((predicted == targets).sum()),
            records=len(targets),
        )
        return {
            "retained_trials": len(targets),
            "consumer_hash": decoder_hash,
            "snapshot_sha256": snapshot_hashes[str(step)],
        }

    tc = TrainConfig(
        updates=cfg["acquisition_updates"],
        batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        gradient_clip=1,
        checkpoints=tuple(steps),
        query_batch_size=128,
        device=device,
    )
    result = acquire(
        p,
        make,
        adapter,
        data["train_fit"],
        data["val_id"],
        tc,
        seed=actual_seed,
        checkpoint_evaluator=retain,
    )
    assert module_hash(p) == source_hash
    assert all(v.grad is None for v in p.parameters())
    report = {
        "generator_seed": cfg["generator_seed"],
        "consumer_seed": consumer_seed,
        "actual_consumer_seed": actual_seed,
        "initial_consumer_hash": expected_initial,
        "producer_hash": source_hash,
        "producer_unchanged": True,
        "producer_gradients_absent": True,
        "curve": result.curve,
        "costs": result.costs,
        "snapshot_ages": ages,
        "fit_records": len(data["train_fit"]),
        "fit_canonical_examples": len(set(data["train_fit"].example_ids)),
        "query_records": len(data["val_id"]),
        "selection": "No checkpoint selection; all declared acquisition ages retained",
    }
    write_json(output / "acquisition.json", report)
    return report


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--consumer-seed", type=int, required=True)
    ap.add_argument("--device", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_text())
    if args.consumer_seed not in cfg["consumer_seeds"]:
        raise ValueError("Unregistered consumer seed")
    parent = Path(cfg["parent_run"])
    path = parent / "checkpoint.pt"
    assert digest(path) == cfg["parent_checkpoint_sha256"]
    assert json.loads((parent / "status.json").read_text())["stage"] == "complete"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["config"]["slots"] == saved["config"]["alphabet"] == 4
    assert saved["binding"]["dataset_complete_sha256"] == digest(
        Path(cfg["dataset"]) / "complete.json"
    )
    for relative, expected in saved["binding"]["sources"].items():
        assert digest(ROOT / relative) == digest(parent / "sources" / relative) == expected
    binding = request(
        args.output,
        cfg,
        cfg["dataset"],
        "Stage 2 development: frozen four-slot producer; wholly fresh consumers; ID only",
    )
    for path in (Path(__file__).resolve(), args.config.resolve()):
        relative = str(path.relative_to(ROOT.resolve()))
        binding["sources"][relative] = digest(path)
        target = args.output / "sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    binding.update(
        consumer_seed=args.consumer_seed,
        device=args.device,
        parent_checkpoint_sha256=cfg["parent_checkpoint_sha256"],
        inherited_joint_costs=saved["training"]["costs"],
    )
    write_json(args.output / "request.json", binding)
    started = time.perf_counter()
    try:
        status(args.output, "loading")
        data = load(cfg["dataset"], args.device, final=False)
        p = producer("learned", saved["config"], cfg["generator_seed"], args.device)
        p.load_state_dict(saved["producer"])
        assert module_hash(p) == saved["producer_hash"]
        report = measure(
            args.output, p, saved["config"], data, cfg, args.consumer_seed, args.device, binding
        )
        assert digest(parent / "checkpoint.pt") == cfg["parent_checkpoint_sha256"]
        assert all(digest(ROOT / k) == v for k, v in binding["sources"].items())
        status(
            args.output,
            "complete",
            updates=cfg["acquisition_updates"],
            elapsed_seconds=time.perf_counter() - started,
            final_id_accuracy=report["curve"][-1]["exact_accuracy"],
        )
    except BaseException as exc:
        status(
            args.output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()
