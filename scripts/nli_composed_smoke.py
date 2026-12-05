"""Exercise the native eight-slot NLI training objective on the sealed composition corpus."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.nli_paper_control.data import checksum, learner_arrays, verify
from experiments.nli_paper_control.model import make_pair, objective, set_temperatures
from experiments.nli_paper_control.run import atomic_save, evaluate
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.experiments.io import new_run
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.training.acquisition import assert_fresh_consumer
from language_regularisation.training.core import BatchSchedule


def validation(models, arrays, condition, path):
    metrics = evaluate(*models, arrays, 8, "cpu", condition=condition, output=path)
    truth = arrays["y"][:, 3:].numpy().astype(np.int16) + 1
    with np.load(path) as saved:
        exact = (saved["predictions"] == truth).all(axis=-1)
        if (not np.array_equal(exact, saved["correct"]) or int(exact.sum()) != metrics["correct"]
                or saved["codes"].shape != (len(truth), 8)
                or not np.isfinite(saved["probabilities"]).all() or not math.isfinite(metrics["loss"])):
            raise ValueError("Validation readback failed")
    return metrics


def run(config_path, data, output):
    production = json.loads(config_path.read_text())
    manifest = verify(data)
    if (manifest.get("corpus_id") != production["corpus_id"] or manifest["seed"] != production["data_seed"]
            or manifest["counts"] != production["counts"]):
        raise ValueError("The corpus generation identity, seed or split sizes differ from the recipe")
    out = new_run(output)
    config = copy.deepcopy(production)
    config.update(device="cpu", cpu_threads=4, updates=24, batch_size=12, query_batch_size=8,
                  validation_interval=24, progress_interval=1,
                  selection="Fixed, bounded smoke endpoint; development validation only")
    config.pop("gpu_uuid")
    config["annealing"].update(steps=config["updates"], source="Compressed exponential clock for the smoke test")
    write_json(out / "config.json", config)
    torch.set_num_threads(config["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(config["seed"])
    model_config = SymbolicConfig(**config["model"])
    models = make_pair(model_config, config["annealing"])
    assert_fresh_consumer(*models)
    names = ("producer", "interpreter")
    initial = {name: module_hash(model) for name, model in zip(names, models)}
    initial_state = [{name: p.detach().clone() for name, p in model.named_parameters()} for model in models]
    params = [p for model in models for p in model.parameters()]
    optimiser = torch.optim.Adam(params, lr=config["learning_rate"])

    # The native learner loader exposes only observable x/y. Split counts also bind
    # this pool to the same order as the production runner before sampling.
    fit, outer, val = (learner_arrays(data, split) for split in ("train_fit", "train_outer_query", "val_id"))
    if any(set(arrays) != {"x", "y"} for arrays in (fit, outer, val)):
        raise ValueError("Unexpected learner fields")
    train = {k: torch.cat((fit[k], outer[k])) for k in ("x", "y")}
    del fit, outer
    validation_ids = torch.randperm(len(val["x"]), generator=torch.Generator().manual_seed(
        seed_for("nli-composition-smoke-validation", config["seed"])))[:128]
    val = {k: v[validation_ids] for k, v in val.items()}
    write_json(out / "validation-indices.json", validation_ids.tolist())
    schedule = BatchSchedule(len(train["x"]), config["batch_size"], seed_for("nli-paper-task-order", config["seed"]))
    initial_validation = validation(models, val, "identity", out / "initial-validation.npz")
    trace, sampled = [], []
    start = time.perf_counter()
    for step in range(1, config["updates"] + 1):
        temperatures = set_temperatures(*models, config["annealing"], step)
        ids = schedule.next()
        sampled.extend(ids.tolist())
        x, y = (train[k][ids].long() + 1 for k in ("x", "y"))
        for model in models:
            model.train()
        optimiser.zero_grad(set_to_none=True)
        loss, detail = objective(*models, x, y, config["reuse_weight"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        norms = {name: float(torch.stack([p.grad.detach().square().sum() for p in model.parameters()
                                         if p.grad is not None]).sum().sqrt())
                 for name, model in zip(names, models)}
        grad = torch.nn.utils.clip_grad_norm_(params, config["gradient_clip"], error_if_nonfinite=True)
        if not all(v > 0 and math.isfinite(v) for v in norms.values()):
            raise FloatingPointError(f"Unexpected module gradient at update {step}: {norms}")
        optimiser.step()
        trace.append({"update": step, "temperatures": temperatures, "loss": float(loss.detach()),
                      "nll": float(detail["nll"]), "reuse": float(detail["reuse"]),
                      "pre_clip_gradient_norm": float(grad), "module_gradient_norms": norms})
    elapsed = time.perf_counter() - start
    write_json(out / "training.json", trace)
    write_json(out / "training-indices.json", sampled)
    final = {name: module_hash(model) for name, model in zip(names, models)}
    deltas = {label: float(torch.stack([(p.detach() - old[name]).square().sum()
                       for name, p in model.named_parameters()]).sum().sqrt())
              for label, model, old in zip(names, models, initial_state)}
    if any(initial[k] == final[k] or not (math.isfinite(deltas[k]) and deltas[k] > 0) for k in names):
        raise FloatingPointError("A model did not receive a finite parameter update")
    manifest_hash = checksum(data / "manifest.json")
    checkpoint = out / "checkpoint.pt"
    atomic_save({"format": "nli-paper-control-v1", "architecture": "nli", "config": config,
                 "model_config": config["model"], "runtime_temperatures": temperatures,
                 "producer": models[0].state_dict(), "consumer": models[1].state_dict(),
                 "data_manifest_sha256": manifest_hash, "update": config["updates"], "seed": config["seed"],
                 "producer_hash": final["producer"], "consumer_hash": final["interpreter"]}, checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored = make_pair(SymbolicConfig(**payload["model_config"]), config["annealing"])
    for name, key, model in zip(names, ("producer", "consumer"), restored):
        model.load_state_dict(payload[key])
        if module_hash(model) != final[name]:
            raise ValueError("Restored weights differ")
    set_temperatures(*restored, config["annealing"], payload["update"])
    eval_stats = {}
    with TemporaryDirectory(dir=out) as tempdir:
        for condition in ("identity", "hard_code"):
            target = out / f"validation-{condition}.npz"
            eval_stats[condition] = validation(models, val, condition, target)
            repeat = Path(tempdir) / f"{condition}.npz"
            stats = validation(restored, val, condition, repeat)
            with np.load(target) as original, np.load(repeat) as reloaded:
                if (stats != eval_stats[condition] or
                        any(not np.array_equal(original[key], reloaded[key]) for key in original.files)):
                    raise ValueError("Restored predictions differ")
    report = {"scope": "Fresh seed-0 CPU pipeline smoke", "production_config": str(config_path),
              "production_config_sha256": checksum(config_path), "dataset": str(data.resolve()),
              "data_manifest_sha256": manifest_hash, "data_seed": manifest["seed"],
              "production_clock": production["updates"], "smoke_clock": config["updates"],
              "seed": config["seed"], "elapsed_training_seconds": elapsed, "cpu_threads": config["cpu_threads"],
              "batch_size": config["batch_size"], "training_population": len(train["x"]),
              "distinct_train_specs_sampled": len(set(sampled)), "learner_fields": ["x", "y"],
              "objective": config["objective"], "first_update": trace[0], "last_update": trace[-1],
              "initial_weight_hashes": initial, "final_weight_hashes": final, "weight_change_l2": deltas,
              "initial_validation": initial_validation, "final_validation": eval_stats,
              "checkpoint_sha256": checksum(checkpoint), "reload_arrays_bit_identical": True}
    write_json(out / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.data, args.output)
