"""Source-bound two-GPU replication of fixed oracle/continuous decoder acquisition."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest
from experiments.object_selection.run import ROOT, sources, status
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import seed_for, write_json


def read(path):
    return json.loads(Path(path).read_text())


def summarise(root, cfg):
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    rows, costs, verified = [], {}, {"id_checkpoints": 0, "control_arrays": 0}
    for condition, spec in cfg["conditions"].items():
        costs[condition] = {}
        initial_hashes = []
        for seed in cfg["all_seeds"]:
            old = seed not in cfg["new_seeds"]
            out = (Path(spec["existing_root"]) if old else root / condition) / f"consumer-{seed}"
            assert read(out / "status.json")["stage"] == "complete"
            acq = read(out / "acquisition.json")
            req = read(out / "request.json")
            assert acq["consumer_seed"] == seed
            assert acq["actual_consumer_seed"] == seed_for("selection-evaluation-consumer", 0, seed)
            assert acq["costs"]["consumer_updates"] == 8192
            assert acq["producer_unchanged"] and acq["producer_gradients_absent"]
            assert all(
                digest(ROOT / k) == digest(out / "sources" / k) == v
                for k, v in req["sources"].items()
            )
            assert req["dataset_complete_sha256"] == digest(Path(cfg["dataset"]) / "complete.json")
            initial_hashes.append(acq["initial_consumer_hash"])
            ids = [r["id"] for r in manifest["splits"]["val_id"]]
            target = np.array([r["target"] for r in manifest["splits"]["val_id"]])
            assert read(out / "evaluation-records.json") == ids
            for row in acq["curve"]:
                step = row["updates"]
                a = np.load(out / f"step-{step}-trials.npz")
                assert np.array_equal(a["target"], target)
                assert np.array_equal(a["correct"], a["predicted"] == target)
                assert abs(float(a["correct"].mean()) - row["exact_accuracy"]) < 1e-7
                assert digest(out / f"decoder-step-{step}.pt") == row["snapshot_sha256"]
                verified["id_checkpoints"] += 1
            costs[condition][str(seed)] = {"historical": old, **acq["costs"]}
            for step in cfg["evaluation_updates"]:
                if condition == "oracle":
                    summary = read(out / "summary.json")
                    controls = [
                        (
                            out / f"controls-{step}" / split,
                            summary["evaluations"][str(step)][split],
                            split,
                            "record-ids.json",
                        )
                        for split in ["val_id", "test_ood"]
                    ]
                else:
                    folder = "ood-at2048" if step == 2048 else "ood"
                    eval_root = Path(spec["existing_root"]) / folder if old else out / folder
                    summary = read(eval_root / "summary.json")
                    assert read(eval_root / "status.json")["stage"] == "complete"
                    label = next(iter(summary["reports"]))
                    report = summary["reports"][label]["decoders"][str(seed)]
                    saved = torch.load(
                        out / f"decoder-step-{step}.pt", map_location="cpu", weights_only=False
                    )
                    assert report["producer_hash"] == saved["producer_hash"] == acq["producer_hash"]
                    assert report["consumer_hash"] == saved["consumer_hash"]
                    controls = [(eval_root / label / str(seed), report, "test_ood", None)]
                    assert read(eval_root / "record-ids.json") == [
                        r["id"] for r in manifest["splits"]["test_ood"]
                    ]
                for path, report, split, id_file in controls:
                    records = manifest["splits"][split]
                    target = np.array([r["target"] for r in records])
                    a = np.load(path / "trials.npz")
                    assert np.array_equal(a["target"], target)
                    if id_file:
                        assert read(path / id_file) == [r["id"] for r in records]
                    if condition == "oracle":
                        assert np.array_equal(
                            a["code_ids_shape_colour_size"],
                            np.array([r["factors"] for r in records])[:, [2, 0, 1]],
                        )
                    for kind in ["identity", "no_code"]:
                        assert np.array_equal(
                            a[kind + "_correct"], a[kind + "_predicted"] == target
                        )
                        assert int(a[kind + "_correct"].sum()) == report[kind]["correct"]
                        assert float(a[kind + "_correct"].mean()) == report[kind]["accuracy"]
                        verified["control_arrays"] += 1
                    if split == "test_ood":
                        rows.append(
                            {
                                "condition": condition,
                                "consumer_seed": seed,
                                "historical": old,
                                "updates": step,
                                "id_accuracy": next(
                                    x["exact_accuracy"]
                                    for x in acq["curve"]
                                    if x["updates"] == step
                                ),
                                "ood_accuracy": report["identity"]["accuracy"],
                                "ood_correct": report["identity"]["correct"],
                                "no_code_accuracy": report["no_code"]["accuracy"],
                            }
                        )
        assert len(initial_hashes) == len(set(initial_hashes)) == 10
    aggregates = {}
    for condition in cfg["conditions"]:
        aggregates[condition] = {}
        for step in cfg["evaluation_updates"]:
            selected = [r for r in rows if r["condition"] == condition and r["updates"] == step]
            assert sorted(r["consumer_seed"] for r in selected) == cfg["all_seeds"]
            v = np.array([r["ood_accuracy"] for r in selected])
            aggregates[condition][str(step)] = {
                "mean": float(v.mean()),
                "sample_sd": float(v.std(ddof=1)),
                "median": float(np.median(v)),
                "minimum": float(v.min()),
                "maximum": float(v.max()),
                "perfect_decoders": int((v == 1).sum()),
                "decoder_count": len(v),
                "mean_id": float(np.mean([r["id_accuracy"] for r in selected])),
            }
    write_json(
        root / "summary.json",
        {
            "rows": rows,
            "aggregates": aggregates,
            "costs": costs,
            "scope": cfg["scope"],
            "test_id_evaluated": False,
        },
    )
    write_json(
        root / "verification.json",
        {
            **verified,
            "all20_initialisations_distinct_within_condition": True,
            "exact_oracle_codes_verified": True,
            "all_declared_seeds_and_ages_present": True,
        },
    )
    plt = use_headless()
    fig, ax = plt.subplots(figsize=(6.3, 4))
    for i, condition in enumerate(cfg["conditions"]):
        selected = [r for r in rows if r["condition"] == condition and r["updates"] == 8192]
        values = np.array([r["ood_accuracy"] for r in selected]) * 100
        offsets = np.linspace(-0.14, 0.14, len(values))
        ax.scatter(i + offsets, values, label=condition)
        ax.hlines(values.mean(), i - 0.22, i + 0.22, color="black", linewidth=2)
    ax.set_xticks(range(len(cfg["conditions"])), list(cfg["conditions"]))
    ax.set_ylim(0, 102)
    ax.set_ylabel("OOD accuracy after 8,192 decoder updates (%)")
    fig.tight_layout()
    save_figure(
        fig,
        root / "seed-comparison.pdf",
        title="Ten decoder seeds per fixed interface",
        data=rows,
        close=True,
    )
    return aggregates


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = read(args.config)
    root = args.output
    assert cfg["new_seeds"] == list(range(2002, 2010))
    assert cfg["all_seeds"] == list(range(2000, 2010))
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    (root / "eval-configs").mkdir()
    bindings = sources()
    paths = [
        Path(__file__).resolve(),
        args.config.resolve(),
        ROOT / "scripts/run_selection_stage2.py",
        ROOT / "scripts/evaluate_selection_seed_ood.py",
    ]
    paths += [
        Path(spec[k]).resolve() for spec in cfg["conditions"].values() for k in ["config", "script"]
    ]
    for path in paths:
        bindings[str(path.relative_to(ROOT.resolve()))] = digest(path)
    for name in bindings:
        dest = root / "sources" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    historical = {}
    for spec in cfg["conditions"].values():
        for seed in [2000, 2001]:
            p = Path(spec["existing_root"]) / f"consumer-{seed}"
            assert read(p / "status.json")["stage"] == "complete"
            for filename in [
                "request.json",
                "acquisition.json",
                "decoder-step-2048.pt",
                "decoder-step-8192.pt",
            ]:
                historical[str(p / filename)] = digest(p / filename)
    write_json(
        root / "request.json",
        {
            "config": cfg,
            "sources": bindings,
            "historical_hashes": historical,
            "dataset_complete_sha256": digest(Path(cfg["dataset"]) / "complete.json"),
            "gpu_assignment": "seed parity, both conditions for each seed on same GPU",
        },
    )
    stop = threading.Event()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def verify():
        assert all(digest(ROOT / k) == v for k, v in bindings.items())
        assert all(digest(k) == v for k, v in historical.items())

    def lane(gpu):
        lane_dir = root / f"lane-{gpu}"
        lane_dir.mkdir()
        try:
            for seed in cfg["new_seeds"][gpu::2]:
                conditions = list(cfg["conditions"])
                if (seed // 2) % 2:
                    conditions.reverse()
                for condition in conditions:
                    if stop.is_set():
                        return
                    spec = cfg["conditions"][condition]
                    out = root / condition / f"consumer-{seed}"
                    commands = [
                        (
                            "train",
                            [
                                sys.executable,
                                spec["script"],
                                "--config",
                                spec["config"],
                                "--output",
                                str(out),
                                "--consumer-seed",
                                str(seed),
                                "--device",
                                f"cuda:{gpu}",
                            ],
                        )
                    ]
                    if condition == "continuous":
                        model_cfg = read(spec["config"])
                        for step in cfg["evaluation_updates"]:
                            ecfg = root / "eval-configs" / f"{condition}-{seed}-{step}.json"
                            write_json(
                                ecfg,
                                {
                                    "dataset": cfg["dataset"],
                                    "decoder_updates": step,
                                    "consumer_seeds": [seed],
                                    "conditions": {
                                        condition: {
                                            "producer_run": model_cfg["parent_run"],
                                            "decoder_template": str(
                                                out / f"decoder-step-{step}.pt"
                                            ),
                                        }
                                    },
                                },
                            )
                            folder = "ood-at2048" if step == 2048 else "ood"
                            commands.append(
                                (
                                    f"ood-{step}",
                                    [
                                        sys.executable,
                                        "scripts/evaluate_selection_seed_ood.py",
                                        "--config",
                                        str(ecfg),
                                        "--output",
                                        str(out / folder),
                                        "--device",
                                        f"cuda:{gpu}",
                                    ],
                                )
                            )
                    for phase, command in commands:
                        if stop.is_set():
                            return
                        verify()
                        with (root / "logs" / f"{condition}-{seed}-{phase}.log").open("x") as log:
                            process = subprocess.Popen(
                                command, stdout=log, stderr=subprocess.STDOUT, env=env
                            )
                            status(
                                lane_dir,
                                phase,
                                condition=condition,
                                consumer_seed=seed,
                                child_pid=process.pid,
                                command=command,
                            )
                            code = process.wait()
                        if code:
                            raise RuntimeError(
                                f"{condition}/{seed}/{phase} exited {code}; retain all partial output"
                            )
                        verify()
            status(lane_dir, "complete")
        except BaseException:
            stop.set()
            status(lane_dir, "failed_or_interrupted", traceback=traceback.format_exc())
            raise

    try:
        status(root, "running", new_decoders=16, total_decoders=20)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(lane, gpu) for gpu in [0, 1]]
            for future in futures:
                future.result()
        verify()
        status(root, "aggregating_and_verifying")
        aggregates = summarise(root, cfg)
        verify()
        status(root, "complete", total_decoders=20)
        print(json.dumps(aggregates, indent=2))
    except BaseException as exc:
        stop.set()
        status(root, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
