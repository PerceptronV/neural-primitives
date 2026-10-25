"""Continuous 16-value final-loss exact meta-training with before/after acquisition."""

import argparse
import json
import shutil
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.estimator_comparison import validate
from experiments.object_selection.model import SelectionAdapter
from experiments.object_selection.run import ROOT, checkpoint, factory, producer, request, status
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.core import TrainConfig
from language_regularisation.training.meta import meta_objective
from language_regularisation.training.regimes import acquisition_training
from scripts.run_selection_stage3 import acquisition


def inner_config(cfg, device):
    if cfg["meta_checkpoints"] != [cfg["meta_updates"]]:
        raise ValueError("This experiment requires final-only inner query loss")
    return TrainConfig(
        updates=cfg["meta_updates"],
        batch_size=cfg["meta_batch_size"],
        learning_rate=cfg["inner_lr"],
        gradient_clip=1,
        checkpoints=tuple(cfg["meta_checkpoints"]),
        query_batch_size=64,
        device=device,
        checkpoint_activations=True,
    )


@contextmanager
def finite_gradient_hooks(p):
    def check(gradient):
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("Non-finite encoder meta-gradient before optimiser step")
        return gradient

    handles = [v.register_hook(check) for v in p.parameters() if v.requires_grad]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def gradient_summary(p):
    norms = {}
    for name, value in p.named_parameters():
        if value.grad is None or not torch.isfinite(value.grad).all():
            raise FloatingPointError(f"Missing/non-finite encoder meta-gradient: {name}")
        norms[name] = float(value.grad.detach().double().norm())
    return {
        "parameter_gradient_l2": norms,
        "global_gradient_l2": sum(x * x for x in norms.values()) ** 0.5,
        "all_gradients_finite": True,
    }


def preflight(output, p, model_cfg, data, cfg, device):
    before = module_hash(p)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    q = data["train_outer_query"].subset(range(cfg["meta_query_records"]))
    with finite_gradient_hooks(p):
        loss, record = meta_objective(
            p,
            factory("continuous", model_cfg),
            SelectionAdapter(),
            data["train_fit"],
            q,
            inner_config(cfg, device),
            seeds=tuple(
                seed_for("selection-stage4-preflight", i) for i in range(cfg["meta_learners"])
            ),
            backward=True,
        )
    assert module_hash(p) == before
    gradients = gradient_summary(p)
    if gradients["global_gradient_l2"] == 0:
        raise RuntimeError("Zero preflight meta-gradient")
    record.update(
        loss=float(loss),
        gradients=gradients,
        producer_hash=before,
        producer_values_unchanged=True,
        optimiser_updates=0,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device)
        if device.startswith("cuda")
        else None,
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device)
        if device.startswith("cuda")
        else None,
    )
    write_json(output / "preflight.json", record)
    return record


def train_meta(output, p, model_cfg, data, cfg, device, binding):
    initial = module_hash(p)
    previous = {k: v.detach().clone() for k, v in p.named_parameters()}

    def progress(iteration, model, record):
        gradients = gradient_summary(model)
        if not all(torch.isfinite(v).all() for v in model.parameters()):
            raise FloatingPointError("Non-finite encoder parameters after outer update")
        delta = float(
            torch.stack(
                [
                    (v.detach().double() - previous[k].double()).square().sum()
                    for k, v in model.named_parameters()
                ]
            )
            .sum()
            .sqrt()
        )
        for k, v in model.named_parameters():
            previous[k] = v.detach().clone()
        record.update(gradient_diagnostic_after_clip=gradients, producer_update_l2=delta)
        write_json(output / f"iteration-{iteration + 1:04d}.json", record)
        status(
            output,
            "stage4_training",
            iteration=iteration + 1,
            total=cfg["meta_iterations"],
            outer_loss=record["outer_loss"],
            meta_gradient_l2=gradients["global_gradient_l2"],
        )
        if (iteration + 1) % 8 == 0 or iteration + 1 == cfg["meta_iterations"]:
            checkpoint(
                output / "latest.pt",
                model,
                None,
                model_cfg,
                "continuous",
                {"outer_iterations": iteration + 1, "resumable": False},
                binding,
            )

    started = time.perf_counter()
    with finite_gradient_hooks(p):
        logs = acquisition_training(
            p,
            factory("continuous", model_cfg),
            SelectionAdapter(),
            data["train_fit"],
            data["train_outer_query"],
            inner_config(cfg, device),
            iterations=cfg["meta_iterations"],
            learners=cfg["meta_learners"],
            seed=cfg["generator_seed"],
            producer_lr=cfg["producer_lr"],
            callback=progress,
            outer_query_records=cfg["meta_query_records"],
        )
    result = {
        "logs": logs,
        "selection": "Predeclared final outer iteration",
        "selected_outer_iteration": cfg["meta_iterations"],
        "inherited_producer_hash": initial,
        "inherited_joint_costs": binding.get("inherited_joint_costs"),
        "costs": {
            "outer_updates": len(logs),
            "inner_updates": sum(r["consumer_updates"] for r in logs),
            "inner_example_visits": sum(
                r["consumer_updates"] * cfg["meta_batch_size"] for r in logs
            ),
            "flops": sum(r["flops_total_training"] for r in logs),
            "elapsed_seconds": time.perf_counter() - started,
        },
    }
    checkpoint(output / "checkpoint.pt", p, None, model_cfg, "continuous", result, binding)
    write_json(output / "training.json", result)
    return result


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_text())
    parent = Path(cfg["parent_run"])
    assert digest(parent / "checkpoint.pt") == cfg["parent_checkpoint_sha256"]
    saved = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert saved["config"]["slots"] == saved["config"]["alphabet"] == 4
    assert saved["condition"] == cfg["condition"] == "continuous"
    assert saved["config"].get("score_normalisation") is None
    assert saved["binding"]["dataset_complete_sha256"] == digest(
        Path(cfg["dataset"]) / "complete.json"
    )
    for relative, expected in saved["binding"]["sources"].items():
        assert digest(ROOT / relative) == digest(parent / "sources" / relative) == expected
    if not args.preflight:
        pre = Path(cfg["preflight_output"])
        assert json.loads((pre / "process/resource.json").read_text())["status"] == "complete"
        proof = json.loads((pre / "worker/preflight.json").read_text())
        assert (
            proof["producer_hash"] == saved["producer_hash"]
            and proof["gradients"]["all_gradients_finite"]
        )
        assert proof["consumer_updates"] == cfg["meta_learners"] * cfg["meta_updates"]
        prereq = json.loads((pre / "worker/request.json").read_text())
        assert prereq["config"] == cfg
        assert all(digest(ROOT / k) == v for k, v in prereq["sources"].items())
    binding = request(
        args.output,
        cfg,
        cfg["dataset"],
        "Stage4 final-only higher-order preflight"
        if args.preflight
        else "Stage4 final-only exact meta-training development",
    )
    for path in [
        Path(__file__).resolve(),
        args.config.resolve(),
        ROOT / "scripts/run_selection_stage3.py",
    ]:
        relative = str(path.relative_to(ROOT.resolve()))
        binding["sources"][relative] = digest(path)
        dest = args.output / "sources" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    binding.update(
        device=args.device,
        preflight=args.preflight,
        inherited_joint_costs=saved["training"]["costs"],
    )
    write_json(args.output / "request.json", binding)
    model_cfg = {
        **saved["config"],
        **cfg,
        "joint_updates": 0,
        "lr_schedule": None,
        "inherited_joint_updates": saved["config"]["joint_updates"],
        "initialisation": "Warm-start Stage1 producer only; all training/assessment decoders and Adam states fresh",
    }
    started = time.perf_counter()
    try:
        status(args.output, "loading")
        data = load(cfg["dataset"], args.device, final=False)
        p = producer("continuous", model_cfg, cfg["generator_seed"], args.device)
        p.load_state_dict(saved["producer"])
        assert module_hash(p) == saved["producer_hash"]
        write_json(
            args.output / "initial-verification.json",
            {"producer_hash": module_hash(p), "resident_consumer_inherited": False},
        )
        if args.preflight:
            status(args.output, "exact_meta_preflight")
            preflight(args.output, p, model_cfg, data, cfg, args.device)
            status(args.output, "complete", elapsed_seconds=time.perf_counter() - started)
            return
        status(args.output, "baseline_acquisition")
        baseline = acquisition(
            args.output / "baseline-acquisition",
            p,
            model_cfg,
            data,
            updates=cfg["acquisition_updates"],
            checkpoints=cfg["acquisition_checkpoints"],
            labels=cfg["development_consumer_seeds"],
            seed=cfg["generator_seed"],
            device=args.device,
        )
        result = train_meta(args.output, p, model_cfg, data, cfg, args.device, binding)
        status(args.output, "final_acquisition")
        curves = acquisition(
            args.output / "acquisition",
            p,
            model_cfg,
            data,
            updates=cfg["acquisition_updates"],
            checkpoints=cfg["acquisition_checkpoints"],
            labels=cfg["development_consumer_seeds"],
            seed=cfg["generator_seed"],
            device=args.device,
        )
        controls = {}
        for row in curves:
            label = row["consumer_seed"]
            c = factory("continuous", model_cfg)().to(args.device)
            trained = torch.load(
                args.output / "acquisition" / f"consumer-{label}.pt",
                map_location=args.device,
                weights_only=False,
            )
            c.load_state_dict(trained["consumer"])
            assert module_hash(c) == trained["consumer_hash"]
            out = args.output / f"consumer-{label}-controls"
            out.mkdir()
            controls[str(label)] = validate(p, c, data["val_id"], out, args.device)
            write_json(out / "report.json", controls[str(label)])
        assert digest(parent / "checkpoint.pt") == cfg["parent_checkpoint_sha256"]
        assert all(digest(ROOT / k) == v for k, v in binding["sources"].items())
        assert (
            module_hash(p)
            == torch.load(args.output / "checkpoint.pt", map_location="cpu", weights_only=False)[
                "producer_hash"
            ]
        )
        write_json(
            args.output / "summary.json",
            {
                "selected_outer_iteration": cfg["meta_iterations"],
                "producer_hash": module_hash(p),
                "training_costs": result["costs"],
                "acquisition": curves,
                "baseline_acquisition": baseline,
                "baseline_assessment_costs": {
                    k: sum(r["costs"][k] for r in baseline)
                    for k in ["consumer_updates", "flops", "elapsed_seconds"]
                },
                "assessment_controls": controls,
                "assessment_costs": {
                    k: sum(r["costs"][k] for r in curves)
                    for k in ["consumer_updates", "flops", "elapsed_seconds"]
                },
                "inherited_joint_costs": saved["training"]["costs"],
                "run_seconds": time.perf_counter() - started,
                "scope": "ID development only; no resident co-training or OOD/test-ID inference",
            },
        )
        status(
            args.output,
            "complete",
            outer_iterations=cfg["meta_iterations"],
            run_seconds=time.perf_counter() - started,
        )
    except BaseException as exc:
        status(
            args.output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()
