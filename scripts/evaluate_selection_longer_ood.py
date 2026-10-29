"""Explicitly authorised OOD evaluation of the frozen balanced channel comparison."""

import argparse
import json
import shutil
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.ontology import selection_categories
from experiments.object_selection.run import ROOT, factory, producer
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.analysis.interventions import code_statistics, remove_code
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json


def verify_ood_records(records, manifest):
    expected = manifest["splits"]["test_ood"]
    if records.partition != "test_ood" or list(records.record_ids) != [r["id"] for r in expected]:
        raise ValueError("OOD records differ from the complete declared allocation")
    if len(set(records.record_ids)) != len(records.record_ids):
        raise ValueError("Duplicate OOD records")
    counts = Counter(records.task_ids)
    categories = selection_categories("ood", manifest.get("ontology"))
    if set(counts) != {c.identifier for c in categories} or len(set(counts.values())) != 1:
        raise ValueError("Incomplete or imbalanced OOD categories")
    return counts


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", help="Optional fixed device for a bounded grid worker")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if len(args.runs) != len(args.labels) or len(set(args.labels)) != len(args.labels):
        raise ValueError("Each frozen run needs a unique label")
    dataset_hash = digest(args.dataset / "complete.json")
    saved_models, checkpoints, differences = {}, {}, {}
    for label, run in zip(args.labels, args.runs):
        assert json.loads((run / "status.json").read_text())["stage"] == "complete"
        path = run / "checkpoint.pt"
        checkpoints[label] = digest(path)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        assert saved["condition"] in {"learned", "continuous"}
        assert type(saved["config"]["seed"]) is int and saved["config"]["seed"] >= 0
        assert saved["training"]["selected_update"] == saved["config"]["joint_updates"]
        assert saved["binding"]["dataset_complete_sha256"] == dataset_hash
        differences[label] = {}
        for relative, expected_hash in saved["binding"]["sources"].items():
            assert digest(run / "sources" / relative) == expected_hash
            current = digest(ROOT / relative)
            if current != expected_hash:
                # The historical24k trainer predates recovery support. It is not used
                # for inference; all model/data/interface sources must match exactly.
                assert relative == "experiments/object_selection/continue_training.py"
                differences[label][relative] = {"from": expected_hash, "to": current}
        saved_models[label] = saved
    seeds = {label: saved["config"]["seed"] for label, saved in saved_models.items()}
    common_seed = next(iter(seeds.values())) if len(set(seeds.values())) == 1 else None
    current_sources = {
        r: digest(ROOT / r) for s in saved_models.values() for r in s["binding"]["sources"]
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(
        args.output / "request.json",
        {
            "partition": "test_ood",
            "seed": common_seed,
            "seeds": seeds,
            "checkpoint_sha256": checkpoints,
            "dataset_complete_sha256": dataset_hash,
            "runs": {label: str(run.resolve()) for label, run in zip(args.labels, args.runs)},
            "noninference_source_differences": differences,
            "script_sha256": digest(__file__),
            "source_hashes": current_sources,
            "authorisation": "Endpoint OOD assessment queued for the authorised selection experiment",
            "optimiser_updates": 0,
            "selection": "Previously selected final updates; no reselection",
        },
    )
    shutil.copyfile(__file__, args.output / "evaluate_selection_ood.py")
    started = time.perf_counter()
    try:
        # Only this explicit evaluator opens final records; training validation stays ID-only.
        records = load(args.dataset, final=True)["test_ood"]
        manifest = json.loads((args.dataset / "manifest.json").read_text())
        counts = verify_ood_records(records, manifest)
        expected_targets = np.asarray([r["target"] for r in records.rows])
        reports = {}
        for gpu, (condition, saved) in enumerate(saved_models.items()):
            device = args.device or f"cuda:{gpu % 2}"
            model_started = time.perf_counter()
            p = producer(saved["condition"], saved["config"], saved["config"]["seed"], device)
            c = factory(saved["condition"], saved["config"])().to(device)
            p.load_state_dict(saved["producer"])
            c.load_state_dict(saved["consumer"])
            p.eval()
            c.eval()
            assert module_hash(p) == saved["producer_hash"]
            assert module_hash(c) == saved["consumer_hash"]
            output = args.output / condition
            output.mkdir()
            predictions = {"identity": [], "no_code": []}
            targets, programs = [], []
            with torch.inference_mode():
                for start in range(0, len(records), 128):
                    batch = records.batch(slice(start, start + 128), device)
                    z = p(batch["goal"]).validate(hard=True)
                    expected_channel = (
                        "continuous" if saved["condition"] == "continuous" else "discrete"
                    )
                    assert z.channel == expected_channel
                    programs.append(Program(z.values.cpu(), z.mask.cpu(), z.channel))
                    targets.extend(batch["target"].cpu().tolist())
                    for name, code in (("identity", z), ("no_code", remove_code(z))):
                        scores = c(batch["candidates"], code)
                        assert torch.isfinite(scores).all()
                        predictions[name].extend(scores.argmax(-1).cpu().tolist())
            targets = np.asarray(targets)
            assert np.array_equal(targets, expected_targets)
            arrays, report = {"target": targets}, {}
            for name, predicted in predictions.items():
                predicted = np.asarray(predicted)
                correct = predicted == targets
                arrays[f"{name}_predicted"] = predicted
                arrays[f"{name}_correct"] = correct
                report[name] = {
                    "correct": int(correct.sum()),
                    "records": len(targets),
                    "accuracy": float(correct.mean()),
                }
            z = Program(
                torch.cat([z.values for z in programs]),
                torch.cat([z.mask for z in programs]),
                programs[0].channel,
            )
            arrays["channel_values"] = z.values.numpy()
            by_class = defaultdict(lambda: {"correct": 0, "records": 0})
            for task, correct in zip(records.task_ids, arrays["identity_correct"]):
                by_class[task]["records"] += 1
                by_class[task]["correct"] += int(correct)
            report.update(
                channel=z.channel,
                by_class=dict(by_class),
                seed=saved["config"]["seed"],
                code_usage=code_statistics(z) if z.channel == "discrete" else None,
                seconds=time.perf_counter() - model_started,
                checkpoint_sha256=checkpoints[condition],
            )
            np.savez_compressed(output / "trials.npz", **arrays)
            write_json(output / "record-ids.json", list(records.record_ids))
            write_json(output / "report.json", report)
            assert module_hash(p) == saved["producer_hash"]
            assert module_hash(c) == saved["consumer_hash"]
            reports[condition] = report
            del p, c
        assert digest(args.dataset / "complete.json") == dataset_hash
        for label, run in zip(args.labels, args.runs):
            assert digest(run / "checkpoint.pt") == checkpoints[label]
        for relative, expected_hash in current_sources.items():
            assert digest(ROOT / relative) == expected_hash
        write_json(
            args.output / "summary.json",
            {
                "partition": "test_ood",
                "reports": reports,
                "seed": common_seed,
                "seeds": seeds,
                "records": len(records),
                "targets": dict(counts),
                "optimiser_updates": 0,
                "test_id_evaluated": False,
                "checkpoint_and_sources_unchanged": True,
                "seconds": time.perf_counter() - started,
            },
        )
        plt = use_headless()
        fig, ax = plt.subplots(figsize=(6, 4))
        plot_rows = [
            {"condition": name, "seed": report["seed"], **report["identity"]}
            for name, report in reports.items()
        ]
        ax.bar(list(reports), [100 * r["identity"]["accuracy"] for r in reports.values()])
        ax.set_ylim(0, 100)
        ax.set_ylabel("OOD test accuracy (%)")
        fig.tight_layout()
        save_figure(
            fig,
            args.output / "ood-comparison.pdf",
            title=f"Balanced held-out combinations, seeds {sorted(set(seeds.values()))}",
            data=plot_rows,
            close=True,
        )
        write_json(args.output / "status.json", {"stage": "complete"})
        print(json.dumps(reports, indent=2))
    except BaseException as exc:
        write_json(
            args.output / "status.json",
            {
                "stage": "failed_or_interrupted",
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
