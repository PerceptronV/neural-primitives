"""Explicit fixed-rate continuation from verified model, Adam, sampler and RNG state."""

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.training.core import concatenate_records

from .continue_training import train_more
from .data import digest, load
from .estimator_comparison import GradientProbe, validate
from .run import ROOT, checkpoint, factory, producer, request, status


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("parent", "dataset", "output", "config"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings = json.loads(args.config.read_text())
    saved = torch.load(args.parent / "checkpoint.pt", map_location="cpu", weights_only=False)
    recovery = torch.load(args.parent / "recovery.pt", map_location="cpu", weights_only=False)
    assert json.loads((args.parent / "status.json").read_text())["stage"] == "complete"
    assert digest(args.parent / "checkpoint.pt") == settings["parent_checkpoint_sha256"]
    assert digest(args.parent / "recovery.pt") == settings["parent_recovery_sha256"]
    assert saved["condition"] == "learned"
    assert recovery["binding"] == saved["binding"]
    assert (
        saved["training"]["selected_update"]
        == recovery["total_update"]
        == settings["inherited_updates"]
    )
    assert all(
        int(s["step"]) == settings["inherited_updates"]
        for s in recovery["optimiser"]["state"].values()
    )
    assert saved["binding"]["dataset_complete_sha256"] == digest(args.dataset / "complete.json")
    changed = {}
    for relative, expected in saved["binding"]["sources"].items():
        assert digest(args.parent / "sources" / relative) == expected
        current = digest(ROOT / relative)
        if current != expected:
            changed[relative] = {"from": expected, "to": current}
    assert changed == settings["source_transition"]
    total = settings["inherited_updates"] + settings["additional_updates"]
    cfg = {
        **saved["config"],
        "experiment": settings["experiment"],
        "joint_updates": total,
        "learning_rate": settings["learning_rate"],
        "lr_schedule": None,
        "selection": "fixed final cumulative update; ID validation only; no intermediate validation",
        "optimiser": "restored Adam; global gradient clip1; constant continuation LR",
        "initialisation": "restore parent model, Adam moments, sampler and RNG",
        "condition_label": "balanced_discrete_48k_continuation",
        "comparison": "Continue the24k model for24000 further updates at1e-4; no warmup restart",
    }
    binding = request(
        args.output,
        {**cfg, "continuation": settings},
        args.dataset,
        "additional task-only training; restored Adam/sampler/RNG",
    )
    started = time.perf_counter()
    try:
        status(args.output, "verifying_dataset")
        data = load(args.dataset, args.device, final=False)
        p = producer("learned", cfg, settings["seed"], args.device)
        c = factory("learned", cfg)().to(args.device)
        p.load_state_dict(saved["producer"])
        c.load_state_dict(saved["consumer"])
        assert module_hash(p) == saved["producer_hash"]
        assert module_hash(c) == saved["consumer_hash"]
        pool = concatenate_records(
            data["train_fit"], data["train_outer_query"], partition="train_fit"
        )
        indices = np.random.RandomState(cfg["diagnostic_seed"]).choice(
            len(pool), cfg["diagnostic_records"], replace=False
        )
        write_json(
            args.output / "initial-verification.json",
            {
                "producer_hash": module_hash(p),
                "consumer_hash": module_hash(c),
                "inherited_updates": settings["inherited_updates"],
                "parent_optimiser_steps_verified": True,
                "sampler_offset": recovery["schedule"]["offset"],
                "parent_checkpoint_sha256": settings["parent_checkpoint_sha256"],
                "parent_recovery_sha256": settings["parent_recovery_sha256"],
                "diagnostic_record_ids": [pool.record_ids[int(i)] for i in indices],
                "final_records_evaluated": False,
            },
        )
        inherited = {**saved["training"]["costs"], "updates": settings["inherited_updates"]}
        costs = train_more(
            p,
            c,
            pool,
            cfg,
            settings,
            args.device,
            args.output,
            binding,
            inherited,
            diagnostic_callback=GradientProbe(pool.batch(indices, args.device)),
            recovery=recovery,
        )
        status(args.output, "end_only_validation")
        report = validate(p, c, data["val_id"], args.output, args.device)
        report.update(
            costs=costs,
            selected_update=total,
            selection=cfg["selection"],
            passed=report["identity"]["exact_accuracy"] >= cfg["competence_gate"]
            and report["identity"]["exact_accuracy"] - report["no_code"]["exact_accuracy"]
            >= cfg["code_gap_gate"],
        )
        checkpoint(args.output / "checkpoint.pt", p, c, cfg, "learned", report, binding)
        write_json(args.output / "training.json", report)
        status(
            args.output,
            "complete",
            total_updates=total,
            passed=report["passed"],
            run_seconds_excluding_imports=time.perf_counter() - started,
        )
    except BaseException as exc:
        status(
            args.output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()
