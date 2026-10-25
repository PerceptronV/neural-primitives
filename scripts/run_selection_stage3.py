"""Stage 3 task-only reset/persistent continuations with frozen acquisition diagnostics."""

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.estimator_comparison import validate
from experiments.object_selection.model import SelectionAdapter
from experiments.object_selection.run import ROOT, checkpoint, factory, producer, request, status
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.acquisition import acquire, fresh_consumer
from language_regularisation.training.core import TrainConfig
from language_regularisation.training.regimes import _probe_interface, ordinary_training


class MarkedValidation:
    """Audit IDs remain adapter-only metadata, never model inputs."""

    def __init__(self, records):
        self.records = records

    def __getattr__(self, name):
        return getattr(self.records, name)

    def __len__(self):
        return len(self.records)

    def batch(self, indices, device="cpu"):
        batch = self.records.batch(indices, device)
        batch["_audit_record_ids"] = self.records.record_ids[indices]
        return batch


class ResidentRecorder(SelectionAdapter):
    def __init__(self, output, p, c, model_cfg, records, binding):
        super().__init__("learned")
        self.output, self.p, self.current_consumer = output, p, c
        self.model_cfg, self.records, self.binding = model_cfg, records, binding
        self.update = 0
        self.predictions, self.targets, self.ids = [], [], []

    def predict(self, consumer, batch, program):
        self.current_consumer = consumer
        return super().predict(consumer, batch, program)

    def metrics(self, prediction, batch):
        result = super().metrics(prediction, batch)
        if "_audit_record_ids" not in batch:
            return result
        self.predictions.extend(prediction.argmax(-1).detach().cpu().tolist())
        self.targets.extend(batch["target"].detach().cpu().tolist())
        self.ids.extend(batch["_audit_record_ids"])
        if len(self.ids) == len(self.records):
            assert self.ids == list(self.records.record_ids)
            target, predicted = np.array(self.targets), np.array(self.predictions)
            assert np.array_equal(target, self.records.target.cpu().numpy())
            path = self.output / "resident" / f"update-{self.update}"
            path.mkdir(parents=True, exist_ok=False)
            np.savez_compressed(
                path / "trials.npz", target=target, predicted=predicted, correct=predicted == target
            )
            report = {
                "update": self.update,
                "correct": int((predicted == target).sum()),
                "records": len(target),
                "accuracy": float((predicted == target).mean()),
            }
            checkpoint(
                path / "checkpoint.pt",
                self.p,
                self.current_consumer,
                self.model_cfg,
                "learned",
                report,
                self.binding,
            )
            write_json(path / "report.json", report)
            self.predictions.clear()
            self.targets.clear()
            self.ids.clear()
        elif len(self.ids) > len(self.records):
            raise RuntimeError("Resident validation contains excess records")
        return result


def acquisition(
    output,
    p,
    model_cfg,
    data,
    *,
    updates,
    checkpoints,
    labels,
    seed,
    device,
    diagnostic_update=None,
):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "evaluation-records.json", list(data["val_id"].record_ids))
    rows = []
    for label in labels:
        actual_seed = (
            seed_for("selection-evaluation-consumer", seed, label)
            if diagnostic_update is None
            else seed_for("selection-snapshot", seed, diagnostic_update, label)
        )

        class Recorder(SelectionAdapter):
            def __init__(self):
                super().__init__()
                self.predictions, self.targets = [], []

            def metrics(self, prediction, batch):
                self.predictions.extend(prediction.argmax(-1).detach().cpu().tolist())
                self.targets.extend(batch["target"].detach().cpu().tolist())
                return super().metrics(prediction, batch)

        recorder = Recorder()

        def retain(step, _producer, c, recorder=recorder, label=label):
            target, predicted = np.array(recorder.targets), np.array(recorder.predictions)
            assert np.array_equal(target, data["val_id"].target.cpu().numpy())
            np.savez_compressed(
                output / f"consumer-{label}-step-{step}.npz",
                target=target,
                predicted=predicted,
                correct=predicted == target,
            )
            recorder.predictions.clear()
            recorder.targets.clear()
            return {"retained_trials": len(target), "consumer_hash": module_hash(c)}

        initial_hash = module_hash(
            fresh_consumer(factory("learned", model_cfg), actual_seed, device)
        )
        before = module_hash(p)
        result = acquire(
            p,
            factory("learned", model_cfg),
            recorder,
            data["train_fit"],
            data["val_id"],
            TrainConfig(
                updates=updates,
                batch_size=128,
                learning_rate=0.001,
                gradient_clip=1,
                checkpoints=tuple(checkpoints),
                query_batch_size=128,
                device=device,
            ),
            seed=actual_seed,
            checkpoint_evaluator=retain,
        )
        assert module_hash(p) == before
        if 0 in checkpoints:
            assert result.curve[0]["consumer_hash"] == initial_hash
        row = {
            "consumer_seed": label,
            "actual_consumer_seed": actual_seed,
            "initial_consumer_hash": initial_hash,
            "producer_hash": result.producer_hash,
            "curve": result.curve,
            "costs": result.costs,
        }
        # Only terminal assessment weights; no decoder-age bank or ensemble objective.
        torch.save(
            {
                "consumer": result.consumer.state_dict(),
                "producer_hash": before,
                "consumer_hash": module_hash(result.consumer),
                "actual_consumer_seed": actual_seed,
                "updates": updates,
            },
            output / f"consumer-{label}.pt",
        )
        write_json(output / f"consumer-{label}.json", row)
        rows.append(row)
    write_json(output / "curves.json", rows)
    return rows


def train_arm(output, p, c, model_cfg, data, cfg, regime, device, binding):
    probe_indices = []
    # Four records from every category, rather than an unbalanced manifest prefix.
    counts = {}
    for i, task in enumerate(data["val_id"].task_ids):
        if counts.get(task, 0) < 4:
            probe_indices.append(i)
            counts[task] = counts.get(task, 0) + 1
    probe_records = data["val_id"].subset(probe_indices)
    probe = probe_records.batch(slice(None), device)
    write_json(output / "probe-records.json", list(probe_records.record_ids))
    write_json(output / "validation-records.json", list(data["val_id"].record_ids))
    adapter = ResidentRecorder(output, p, c, model_cfg, data["val_id"], binding)
    gradients, snapshot_probes = [], []

    def progress(step, loss):
        adapter.update = step
        if step == 1 or step % 100 == 0 or step % cfg["reset_period"] in (0, 1):
            g = [v.grad.detach() for v in p.parameters() if v.grad is not None]
            assert g and all(torch.isfinite(x).all() for x in g)
            norm = float(torch.stack([x.double().square().sum() for x in g]).sum().sqrt())
            row = {
                "update": step,
                "loss": float(loss),
                "producer_gradient_l2_after_clip": norm,
                "all_producer_gradients_finite": True,
            }
            gradients.append(row)
            write_json(output / "gradient-progress.json", gradients)
            status(
                output,
                "stage3_training",
                regime=regime,
                update=step,
                total=cfg["continuation_updates"],
                loss=float(loss),
            )

    def snapshot(step, model):
        previous = snapshot_probes[-1]["probe"] if snapshot_probes else None
        pp = _probe_interface(
            model,
            adapter.current_consumer,
            SelectionAdapter(),
            probe,
            probe_records.task_ids,
            previous,
        )
        snapshot_probes.append({"update": step, "probe": pp})
        write_json(output / "snapshot-probes.json", snapshot_probes)
        path = output / "producer-diagnostics" / f"update-{step}"
        rows = acquisition(
            path,
            model,
            model_cfg,
            data,
            updates=cfg["snapshot_updates"],
            checkpoints=cfg["snapshot_checkpoints"],
            labels=cfg["snapshot_consumers"],
            seed=cfg["generator_seed"],
            device=device,
            diagnostic_update=step,
        )
        return {
            "learners": rows,
            "costs": {
                "flops": sum(x["costs"]["flops"] for x in rows),
                "elapsed_seconds": sum(x["costs"]["elapsed_seconds"] for x in rows),
            },
            "use": "Frozen-producer acquisition diagnostic only; no selection feedback",
        }

    tc = TrainConfig(
        updates=cfg["continuation_updates"],
        batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        gradient_clip=1,
        checkpoints=(cfg["continuation_updates"],),
        query_batch_size=128,
        device=device,
    )
    c, result = ordinary_training(
        p,
        c,
        factory("learned", model_cfg),
        adapter,
        data["train_fit"],
        data["train_outer_query"],
        MarkedValidation(data["val_id"]),
        tc,
        regime="joint" if regime == "persistent" else "reset",
        seed=cfg["generator_seed"],
        reset_period=cfg["reset_period"],
        probe=probe,
        probe_task_ids=probe_records.task_ids,
        selection_interval=cfg["continuation_updates"]
        if regime == "persistent"
        else cfg["reset_period"],
        snapshot_interval=cfg["snapshot_interval"],
        snapshot_callback=snapshot,
        progress_callback=progress,
    )
    result["inherited_joint_costs"] = binding.get("inherited_joint_costs")
    result["optimiser_initialisation"] = (
        "Fresh Adam in both arms; producer state persists across decoder resets"
    )
    result["parent_checkpoint_sha256"] = cfg["parent_checkpoint_sha256"]
    checkpoint(output / "checkpoint.pt", p, c, model_cfg, "learned", result, binding)
    write_json(output / "training.json", result)
    return p, c, result


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--regime", choices=["persistent", "reset"], required=True)
    ap.add_argument("--device", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_text())
    parent = Path(cfg["parent_run"])
    assert digest(parent / "checkpoint.pt") == cfg["parent_checkpoint_sha256"]
    saved = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert saved["config"]["slots"] == saved["config"]["alphabet"] == 4
    assert saved["binding"]["dataset_complete_sha256"] == digest(
        Path(cfg["dataset"]) / "complete.json"
    )
    for relative, expected in saved["binding"]["sources"].items():
        assert digest(ROOT / relative) == digest(parent / "sources" / relative) == expected
    binding = request(
        args.output, cfg, cfg["dataset"], "Stage 3 ordinary task-only reset/persistent development"
    )
    for path in [Path(__file__).resolve(), args.config.resolve()]:
        relative = str(path.relative_to(ROOT.resolve()))
        binding["sources"][relative] = digest(path)
        dest = args.output / "sources" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    binding.update(
        regime=args.regime, device=args.device, inherited_joint_costs=saved["training"]["costs"]
    )
    write_json(args.output / "request.json", binding)
    model_cfg = {
        **saved["config"],
        **cfg,
        "joint_updates": cfg["continuation_updates"],
        "inherited_joint_updates": saved["config"]["joint_updates"],
        "lr_schedule": None,
        "initialisation": "Parent producer weights; persistent parent decoder or fresh reset decoder; fresh Adam",
    }
    started = time.perf_counter()
    try:
        status(args.output, "loading", regime=args.regime)
        data = load(cfg["dataset"], args.device, final=False)
        p = producer("learned", model_cfg, cfg["generator_seed"], args.device)
        p.load_state_dict(saved["producer"])
        assert module_hash(p) == saved["producer_hash"]
        c = fresh_consumer(
            factory("learned", model_cfg),
            seed_for("selection-reset-initial", cfg["generator_seed"]),
            args.device,
        )
        if args.regime == "persistent":
            c.load_state_dict(saved["consumer"])
            assert module_hash(c) == saved["consumer_hash"]
        write_json(
            args.output / "initial-verification.json",
            {
                "producer_hash": module_hash(p),
                "consumer_hash": module_hash(c),
                "order_seed": seed_for("task-order", cfg["generator_seed"]),
                "optimiser": "Fresh Adam for producer and active consumer in both arms",
            },
        )
        p, c, result = train_arm(
            args.output, p, c, model_cfg, data, cfg, args.regime, args.device, binding
        )
        status(
            args.output, "selected_resident_evaluation", selected_update=result["selected_update"]
        )
        out = args.output / "selected-resident"
        out.mkdir()
        resident = validate(p, c, data["val_id"], out, args.device)
        write_json(out / "report.json", resident)
        status(args.output, "selected_acquisition", selected_update=result["selected_update"])
        curves = acquisition(
            args.output / "selected-acquisition",
            p,
            model_cfg,
            data,
            updates=cfg["acquisition_updates"],
            checkpoints=cfg["acquisition_checkpoints"],
            labels=cfg["development_consumer_seeds"],
            seed=cfg["generator_seed"],
            device=args.device,
        )
        assert digest(parent / "checkpoint.pt") == cfg["parent_checkpoint_sha256"]
        assert all(digest(ROOT / k) == v for k, v in binding["sources"].items())
        write_json(
            args.output / "summary.json",
            {
                "regime": args.regime,
                "selected_update": result["selected_update"],
                "producer_hash": module_hash(p),
                "resident": resident,
                "acquisition": curves,
                "training_costs": result["costs"],
                "inherited_joint_costs": saved["training"]["costs"],
                "assessment_costs": {
                    k: sum(x["costs"][k] for x in curves)
                    for k in ["consumer_updates", "flops", "elapsed_seconds"]
                },
                "run_seconds": time.perf_counter() - started,
            },
        )
        status(
            args.output,
            "complete",
            selected_update=result["selected_update"],
            run_seconds=time.perf_counter() - started,
        )
    except BaseException as exc:
        status(
            args.output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()
