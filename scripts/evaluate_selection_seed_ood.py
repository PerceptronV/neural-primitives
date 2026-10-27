"""Frozen OOD evaluation of paired trained decoders before/after Stage 4."""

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
from experiments.object_selection.run import ROOT, factory, producer, status
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.analysis.interventions import remove_code
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.data.manipulation.categories import categories


def decoder_seeds(cfg):
    seeds = cfg.get("consumer_seeds", [2000, 2001])
    if not isinstance(seeds, list) or not seeds or any(type(x) is not int for x in seeds):
        raise ValueError("Consumer seeds must be a nonempty list of integer labels")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Consumer seed labels must be unique")
    return seeds


def actual_decoder_seed(cfg, seed):
    generator_seed = cfg.get("generator_seed", 0)
    if type(generator_seed) is not int:
        raise ValueError("generator_seed must be an integer")
    return seed_for("selection-evaluation-consumer", generator_seed, seed)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_text())
    seeds = decoder_seeds(cfg)
    decoder_updates = cfg.get("decoder_updates", 2048)
    if not isinstance(decoder_updates, int) or decoder_updates < 1:
        raise ValueError("Expected decoder training budget must be a positive integer")
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {
        str(args.config): digest(args.config),
        str(Path(__file__).resolve()): digest(__file__),
    }
    dataset_hash = digest(Path(cfg["dataset"]) / "complete.json")
    models = {}
    try:
        status(args.output, "verifying")
        for label, spec in cfg["conditions"].items():
            parent = Path(spec["producer_run"])
            assert json.loads((parent / "status.json").read_text())["stage"] == "complete"
            path = parent / "checkpoint.pt"
            hashes[str(path)] = digest(path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            assert saved["binding"]["dataset_complete_sha256"] == dataset_hash
            for relative, expected in saved["binding"]["sources"].items():
                assert digest(ROOT / relative) == digest(parent / "sources" / relative) == expected
                hashes[str(ROOT / relative)] = expected
            models[label] = saved
            for seed in seeds:
                decoder_path = spec["decoder_template"].format(seed=seed)
                hashes[decoder_path] = digest(decoder_path)
                decoder = torch.load(decoder_path, map_location="cpu", weights_only=False)
                assert decoder["producer_hash"] == saved["producer_hash"]
                assert decoder["updates"] == decoder_updates
                assert decoder["actual_consumer_seed"] == actual_decoder_seed(cfg, seed)
        write_json(
            args.output / "request.json",
            {
                "config": cfg,
                "hashes": hashes,
                "dataset_complete_sha256": dataset_hash,
                "partition": "test_ood",
                "authorisation": "User: Check OOD",
                "optimiser_updates": 0,
                "selection": f"Fixed previously trained {decoder_updates}-update decoders",
                "device": args.device,
            },
        )
        shutil.copyfile(__file__, args.output / "evaluator.py")
        started = time.perf_counter()
        records = load(cfg["dataset"], final=True)["test_ood"]
        assert records.partition == "test_ood" and len(records) == 1024
        assert len(set(records.record_ids)) == 1024
        counts = Counter(records.task_ids)
        assert set(counts) == {c.identifier for c in categories("ood")}
        assert set(counts.values()) == {128}
        targets = np.array([r["target"] for r in records.rows])
        write_json(args.output / "record-ids.json", list(records.record_ids))
        reports, plot_rows = {}, []
        for label, spec in cfg["conditions"].items():
            saved = models[label]
            p = producer(saved["condition"], saved["config"], 0, args.device)
            p.load_state_dict(saved["producer"])
            p.eval()
            assert module_hash(p) == saved["producer_hash"]
            per_decoder = {}
            for seed in seeds:
                status(args.output, "evaluating", condition=label, consumer_seed=seed)
                decoder = torch.load(
                    spec["decoder_template"].format(seed=seed),
                    map_location="cpu",
                    weights_only=False,
                )
                c = factory(saved["condition"], saved["config"])().to(args.device)
                c.load_state_dict(decoder["consumer"])
                c.eval()
                assert module_hash(c) == decoder["consumer_hash"]
                predictions = {"identity": [], "no_code": []}
                values = []
                with torch.inference_mode():
                    for start in range(0, len(records), 128):
                        batch = records.batch(slice(start, start + 128), args.device)
                        z = p(batch["goal"]).validate(hard=True)
                        assert torch.isfinite(z.values).all()
                        values.append(z.values.cpu().numpy())
                        for name, code in [("identity", z), ("no_code", remove_code(z))]:
                            scores = c(batch["candidates"], code)
                            assert torch.isfinite(scores).all()
                            predictions[name].extend(scores.argmax(-1).cpu().tolist())
                arrays = {"target": targets, "channel_values": np.concatenate(values)}
                report = {}
                for name, prediction in predictions.items():
                    predicted = np.array(prediction)
                    assert len(predicted) == 1024 and np.all((predicted >= 0) & (predicted < 7))
                    correct = predicted == targets
                    arrays[name + "_predicted"], arrays[name + "_correct"] = predicted, correct
                    by_class = defaultdict(lambda: {"records": 0, "correct": 0})
                    for task, hit in zip(records.task_ids, correct):
                        by_class[task]["records"] += 1
                        by_class[task]["correct"] += int(hit)
                    report[name] = {
                        "correct": int(correct.sum()),
                        "records": 1024,
                        "accuracy": float(correct.mean()),
                        "by_class": dict(by_class),
                    }
                assert module_hash(p) == saved["producer_hash"]
                assert module_hash(c) == decoder["consumer_hash"]
                report.update(
                    producer_hash=saved["producer_hash"],
                    consumer_hash=decoder["consumer_hash"],
                    channel=saved["condition"],
                )
                out = args.output / label / str(seed)
                out.mkdir(parents=True)
                np.savez_compressed(out / "trials.npz", **arrays)
                write_json(out / "report.json", report)
                per_decoder[str(seed)] = report
                plot_rows.append(
                    {
                        "condition": label,
                        "consumer_seed": seed,
                        "ood_accuracy_percent": 100 * report["identity"]["accuracy"],
                    }
                )
                del c
            scores = [x["identity"]["accuracy"] for x in per_decoder.values()]
            reports[label] = {
                "mean_accuracy": float(np.mean(scores)),
                "decoder_range": [min(scores), max(scores)],
                "decoders": per_decoder,
            }
            del p
        assert all(digest(path) == expected for path, expected in hashes.items())
        assert digest(Path(cfg["dataset"]) / "complete.json") == dataset_hash
        write_json(
            args.output / "summary.json",
            {
                "reports": reports,
                "optimiser_updates": 0,
                "test_id_evaluated": False,
                "records_per_decoder": 1024,
                "category_counts": dict(counts),
                "checkpoint_sources_unchanged": True,
                "seconds": time.perf_counter() - started,
                "scope": "Fixed producer/declared trained decoder seeds; previously exposed OOD development set",
            },
        )
        plt = use_headless()
        fig, ax = plt.subplots(figsize=(7, 4))
        names = list(reports)
        means = np.array([reports[k]["mean_accuracy"] for k in names])
        limits = np.array([reports[k]["decoder_range"] for k in names])
        ax.bar(
            names,
            100 * means,
            yerr=100 * np.stack([means - limits[:, 0], limits[:, 1] - means]),
            capsize=3,
        )
        ax.set_ylim(0, 100)
        ax.set_ylabel("OOD accuracy (%)")
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        save_figure(
            fig,
            args.output / "ood-comparison.pdf",
            title=f"Frozen {decoder_updates}-update decoders; range across declared decoder seeds",
            data=plot_rows,
            close=True,
        )
        status(args.output, "complete")
        print(
            json.dumps(
                {
                    k: {"mean": v["mean_accuracy"], "range": v["decoder_range"]}
                    for k, v in reports.items()
                },
                indent=2,
            )
        )
    except BaseException as exc:
        status(
            args.output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()
