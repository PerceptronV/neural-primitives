"""Matched balanced grouped-board continuations, with training-only loss prioritisation."""

import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.training.core import concatenate_records
from language_regularisation.training.regimes import unique_parameters

from .board_sampling import BoardSampler, grouped_prediction, training_losses
from .data import digest, load
from .estimator_comparison import GradientProbe, validate
from .run import ROOT, checkpoint, factory, producer, request, status


def main():
    parser = argparse.ArgumentParser(__doc__)
    for key in ("parent", "dataset", "output", "config"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--condition", choices=("uniform", "priority"), required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings = json.loads(args.config.read_text())
    parent = torch.load(args.parent / "checkpoint.pt", map_location="cpu", weights_only=False)
    recovery = torch.load(args.parent / "recovery.pt", map_location="cpu", weights_only=False)
    assert digest(args.parent / "checkpoint.pt") == settings["parent_checkpoint_sha256"]
    assert digest(args.parent / "recovery.pt") == settings["parent_recovery_sha256"]
    assert parent["binding"] == recovery["binding"]
    assert (
        parent["training"]["selected_update"]
        == recovery["total_update"]
        == settings["inherited_updates"]
    )
    assert parent["binding"]["dataset_complete_sha256"] == digest(args.dataset / "complete.json")
    for relative, expected in parent["binding"]["sources"].items():
        assert digest(ROOT / relative) == digest(args.parent / "sources" / relative) == expected
    total = settings["inherited_updates"] + settings["updates"]
    cfg = {
        **parent["config"],
        "experiment": settings["experiment"],
        "condition_label": args.condition,
        "joint_updates": total,
        "batch_size": settings["boards_per_update"] * settings["candidate_count"],
        "learning_rate": settings["learning_rate"],
        "lr_schedule": None,
        "selection": "fixed final cumulative update; no intermediate validation",
        "initialisation": "restored48k model/Adam; new matched balanced board schedule",
        "comparison": "grouped uniform versus50/50 loss-prioritised boards and views; task CE only",
    }
    binding = request(
        args.output,
        {**cfg, "board_sampling": settings},
        args.dataset,
        "balanced training-only sampling development",
    )
    started = time.perf_counter()
    try:
        data = load(args.dataset, args.device, final=False)
        manifest = json.loads((args.dataset / "manifest.json").read_text())
        sampler = BoardSampler(manifest, settings["sampling_seed"], args.condition == "priority")
        assert sampler.k == settings["candidate_count"]
        assert settings["updates"] * settings["boards_per_update"] % sampler.cover_length == 0
        pool = concatenate_records(
            data["train_fit"], data["train_outer_query"], partition="train_fit"
        )
        bank = data["train_fit"].bank
        assert len(sampler.rows) == len(pool)
        p = producer("learned", cfg, 0, args.device)
        c = factory("learned", cfg)().to(args.device)
        p.load_state_dict(parent["producer"])
        c.load_state_dict(parent["consumer"])
        assert (
            module_hash(p) == parent["producer_hash"] and module_hash(c) == parent["consumer_hash"]
        )
        parameters = unique_parameters(p, c)
        optimiser = torch.optim.Adam(parameters, lr=settings["learning_rate"])
        optimiser.load_state_dict(recovery["optimiser"])
        assert all(
            int(s["step"]) == settings["inherited_updates"] for s in optimiser.state.values()
        )
        for group in optimiser.param_groups:
            group["lr"] = settings["learning_rate"]
        torch.set_rng_state(recovery["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in recovery["cuda_rng"]])
        indices = np.random.RandomState(cfg["diagnostic_seed"]).choice(
            len(pool), cfg["diagnostic_records"], replace=False
        )
        probe = GradientProbe(pool.batch(indices, args.device))
        initial = {
            "producer_hash": module_hash(p),
            "consumer_hash": module_hash(c),
            "parent_optimiser_steps": settings["inherited_updates"],
            "diagnostic_record_ids": [pool.record_ids[int(i)] for i in indices],
            "sampling_seed": settings["sampling_seed"],
        }
        write_json(args.output / "initial-verification.json", initial)
        trace, refreshes = [], []
        seen = set()
        sequence = hashlib.sha256()
        sample_loss_sum = 0.0
        sample_count = 0

        def record_probe(step):
            p.eval()
            c.eval()
            trace.append(probe(settings["inherited_updates"] + step, p, c))
            write_json(args.output / "gradient-probes.json", trace)

        record_probe(0)
        with FlopCounterMode(display=False) as counter:
            for step in range(1, settings["updates"] + 1):
                if (step - 1) % settings["refresh_interval"] == 0:
                    start = time.perf_counter()
                    losses = training_losses(p, c, bank, sampler)
                    sampler.refresh(losses)
                    refreshes.append(
                        {
                            "before_additional_update": step,
                            "mean_training_loss": float(losses.mean()),
                            "seconds": time.perf_counter() - start,
                        }
                    )
                    write_json(args.output / "mining-refreshes.json", refreshes)
                boards, queries = sampler.next(settings["boards_per_update"])
                sequence.update(
                    ("\0".join(sampler.rows[int(i)]["task"] for i in queries) + "\0").encode()
                )
                seen.update(pool.example_ids[int(i)] for i in queries)
                sample_loss_sum += float(sampler.losses[queries].sum())
                sample_count += len(queries)
                p.train()
                c.train()
                optimiser.zero_grad(set_to_none=True)
                scores, targets = grouped_prediction(p, c, bank, sampler, boards, queries)
                loss = F.cross_entropy(scores, targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite grouped loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1)
                optimiser.step()
                if step % settings["diagnostic_interval"] == 0 or step == settings["updates"]:
                    record_probe(step)
                if step % 100 == 0:
                    status(
                        args.output,
                        "training",
                        additional_update=step,
                        total_update=settings["inherited_updates"] + step,
                        loss=float(loss.detach()),
                        mean_mined_sample_loss=sample_loss_sum / sample_count,
                    )
                if step % settings["save_interval"] == 0 or step == settings["updates"]:
                    state = {
                        "format": "balanced-board-recovery-v1",
                        "producer": p.state_dict(),
                        "consumer": c.state_dict(),
                        "optimiser": optimiser.state_dict(),
                        "sampler": sampler.state_dict(),
                        "total_update": settings["inherited_updates"] + step,
                        "additional_update": step,
                        "binding": binding,
                        "settings": settings,
                        "model_config": cfg,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all(),
                        "seen_examples": sorted(seen),
                        "target_sequence_sha256": sequence.hexdigest(),
                        "gradient_probes": trace,
                        "refreshes": refreshes,
                        "elapsed_seconds": time.perf_counter() - started,
                        "flops": int(counter.get_total_flops()),
                        "inherited_costs": parent["training"]["costs"],
                    }
                    tmp = args.output / "recovery.tmp"
                    torch.save(state, tmp)
                    tmp.replace(args.output / "recovery.pt")
            training_seconds = time.perf_counter() - started
            flops = int(counter.get_total_flops())
        assert len(sampler.target_counts) == 56 and len(set(sampler.target_counts.values())) == 1
        status(args.output, "end_only_validation")
        report = validate(p, c, data["val_id"], args.output, args.device)
        report.update(
            selected_update=total,
            selection=cfg["selection"],
            condition=args.condition,
            target_counts=dict(sampler.target_counts),
            target_sequence_sha256=sequence.hexdigest(),
            mean_mined_sample_loss=sample_loss_sum / sample_count,
            costs={
                "updates": settings["updates"],
                "total_updates": total,
                "examples_seen": sample_count,
                "distinct_examples": len(seen),
                "elapsed_seconds": training_seconds,
                "flops": flops,
                "mining_seconds": sum(r["seconds"] for r in refreshes),
                "inherited_costs": parent["training"]["costs"],
            },
        )
        checkpoint(args.output / "checkpoint.pt", p, c, cfg, "learned", report, binding)
        write_json(args.output / "training.json", report)
        status(
            args.output, "complete", total_updates=total, run_seconds=time.perf_counter() - started
        )
    except BaseException as exc:
        status(
            args.output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()
