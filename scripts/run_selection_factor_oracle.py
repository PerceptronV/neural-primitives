"""Privileged fixed shape-colour-size language; decoder-only acquisition and OOD."""

import argparse
import json
import shutil
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.object_selection.model import SelectionAdapter
from experiments.object_selection.run import ROOT, factory, request, status
from language_regularisation.analysis.interventions import remove_code
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.data.manipulation.categories import categories
from language_regularisation.training.acquisition import acquire, fresh_consumer
from language_regularisation.training.core import TrainConfig
from scripts.run_selection_stage2 import checkpoint_steps


class ShapeColourSizeOracle(nn.Module):
    """Exact category factors, reordered from corpus colour-size-shape to requested slots."""

    def __init__(self):
        super().__init__()
        self.register_buffer("factor_order", torch.tensor([2, 0, 1], dtype=torch.long))

    def forward(self, factors):
        if factors.ndim != 2 or factors.shape[1] != 3 or factors.dtype != torch.long:
            raise ValueError("Oracle requires integer colour-size-shape factors")
        if not ((factors >= 0) & (factors < 4)).all():
            raise ValueError("Oracle factor outside four-value vocabulary")
        values = F.one_hot(factors.index_select(1, self.factor_order), 4).float()
        return Program(
            values, torch.ones(values.shape[:2], dtype=torch.bool, device=values.device), "discrete"
        )


def measure(output, p, model_config, data, cfg, consumer_seed, device, binding):
    if data["train_fit"].partition != "train_fit" or data["val_id"].partition != "val_id":
        raise ValueError("Stage 2 development requires train-fit and ID-validation only")
    actual_seed = seed_for("selection-evaluation-consumer", cfg["generator_seed"], consumer_seed)
    make = factory("oracle", model_config)
    expected_initial = module_hash(fresh_consumer(make, actual_seed, device))
    source_hash = module_hash(p)
    steps, ages = checkpoint_steps(cfg["acquisition_updates"], cfg["acquisition_checkpoints"])
    write_json(output / "evaluation-records.json", list(data["val_id"].record_ids))
    write_json(output / "snapshot-ages.json", ages)

    class RecordingAdapter(SelectionAdapter):
        def __init__(self):
            super().__init__("oracle")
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


def evaluate_control(output, p, c, records, device):
    if records.partition not in {"val_id", "test_ood"}:
        raise ValueError("Oracle control evaluates ID validation or authorised OOD only")
    output.mkdir(parents=True, exist_ok=False)
    before = (module_hash(p), module_hash(c))
    p.eval()
    c.eval()
    predictions = {"identity": [], "no_code": []}
    targets, codes = [], []
    with torch.inference_mode():
        for start in range(0, len(records), 128):
            batch = records.batch(slice(start, start + 128), device)
            z = p(batch["factors"]).validate(hard=True)
            assert torch.equal(z.ids, batch["factors"][:, [2, 0, 1]])
            codes.extend(z.ids.cpu().tolist())
            targets.extend(batch["target"].cpu().tolist())
            for name, code in [("identity", z), ("no_code", remove_code(z))]:
                scores = c(batch["candidates"], code)
                assert torch.isfinite(scores).all()
                predictions[name].extend(scores.argmax(-1).cpu().tolist())
    targets = np.asarray(targets)
    assert np.array_equal(targets, records.target.cpu().numpy())
    arrays = {"target": targets, "code_ids_shape_colour_size": np.asarray(codes)}
    report = {}
    for name, predicted in predictions.items():
        predicted = np.asarray(predicted)
        correct = predicted == targets
        arrays[name + "_predicted"], arrays[name + "_correct"] = predicted, correct
        by_class = defaultdict(lambda: {"records": 0, "correct": 0})
        for task, hit in zip(records.task_ids, correct):
            by_class[task]["records"] += 1
            by_class[task]["correct"] += int(hit)
        report[name] = {
            "correct": int(correct.sum()),
            "records": len(targets),
            "accuracy": float(correct.mean()),
            "by_class": dict(by_class),
        }
    assert before == (module_hash(p), module_hash(c))
    np.savez_compressed(output / "trials.npz", **arrays)
    write_json(output / "record-ids.json", list(records.record_ids))
    write_json(output / "report.json", report)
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
    assert cfg["slot_order"] == ["shape", "colour", "size"]
    assert cfg["slots"] == 3 and cfg["alphabet"] == 4 and cfg["condition"] == "oracle"
    assert args.consumer_seed in cfg["consumer_seeds"]
    binding = request(
        args.output,
        cfg,
        cfg["dataset"],
        "User-authorised privileged goal-factor oracle; decoder-only ID/OOD control",
    )
    for path in [
        Path(__file__).resolve(),
        args.config.resolve(),
        ROOT / "scripts/run_selection_stage2.py",
    ]:
        name = str(path.relative_to(ROOT.resolve()))
        binding["sources"][name] = digest(path)
        target = args.output / "sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    binding.update(
        consumer_seed=args.consumer_seed,
        device=args.device,
        inherited_training_costs={"updates": 0},
        oracle_supervision="True goal shape/colour/size only; no candidate labels",
    )
    write_json(args.output / "request.json", binding)
    started = time.perf_counter()
    try:
        status(args.output, "loading")
        data = load(cfg["dataset"], args.device, final=False)
        p = ShapeColourSizeOracle().to(args.device)
        assert not list(p.parameters())
        report = measure(args.output, p, cfg, data, cfg, args.consumer_seed, args.device, binding)
        results = {}
        for step in cfg["evaluation_updates"]:
            saved = torch.load(
                args.output / f"decoder-step-{step}.pt", map_location="cpu", weights_only=False
            )
            assert saved["updates"] == step and saved["producer_hash"] == module_hash(p)
            c = factory("oracle", cfg)().to(args.device)
            c.load_state_dict(saved["consumer"])
            assert module_hash(c) == saved["consumer_hash"]
            results[str(step)] = {
                "val_id": evaluate_control(
                    args.output / f"controls-{step}" / "val_id", p, c, data["val_id"], args.device
                )
            }
        del data, c
        status(args.output, "ood_evaluation")
        records = load(cfg["dataset"], final=True)["test_ood"]
        assert len(records) == len(set(records.record_ids)) == 1024
        counts = Counter(records.task_ids)
        assert set(counts) == {x.identifier for x in categories("ood")}
        assert set(counts.values()) == {128}
        for step in cfg["evaluation_updates"]:
            saved = torch.load(
                args.output / f"decoder-step-{step}.pt", map_location="cpu", weights_only=False
            )
            c = factory("oracle", cfg)().to(args.device)
            c.load_state_dict(saved["consumer"])
            assert module_hash(c) == saved["consumer_hash"]
            results[str(step)]["test_ood"] = evaluate_control(
                args.output / f"controls-{step}" / "test_ood", p, c, records, args.device
            )
        assert all(digest(ROOT / k) == v for k, v in binding["sources"].items())
        assert digest(Path(cfg["dataset"]) / "complete.json") == binding["dataset_complete_sha256"]
        write_json(
            args.output / "summary.json",
            {
                "acquisition": report,
                "evaluations": results,
                "producer_parameters": 0,
                "slot_order": cfg["slot_order"],
                "test_id_evaluated": False,
                "run_seconds": time.perf_counter() - started,
                "scope": "Privileged exact goal factors; candidate pixels only; no learned encoder",
            },
        )
        status(
            args.output,
            "complete",
            updates=cfg["acquisition_updates"],
            run_seconds=time.perf_counter() - started,
        )
    except BaseException as exc:
        status(
            args.output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()
