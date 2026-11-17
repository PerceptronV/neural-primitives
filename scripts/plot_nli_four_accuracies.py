"""Plot original soft validation and four-way execution at saved NLI checkpoints."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from experiments.nli_paper_control.data import checksum, learner_arrays, verify
from experiments.nli_paper_control.hardening import CONDITIONS, evaluate_all
from experiments.nli_paper_control.model import make_pair, set_temperatures
from experiments.nli_paper_control.run import ROOT, verify_sources
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.models.symbolic import SymbolicConfig

GPU = "GPU-56feab46-0cb2-c004-f96d-cbf569729df0"


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cached-history",
        type=Path,
        help="Reuse verified prior four-mode measurements without GPU execution",
    )
    args = parser.parse_args()
    base = args.training.resolve()
    out = args.output.resolve()
    assert read(base / "status.json")["status"] == "complete"
    assert read(base / "exit.json")["exit_code"] == 0
    assert checksum(base / "checkpoint.pt") == read(base / "status.json")["checkpoint_sha256"]
    req = read(base / "request.json")
    if args.cached_history:
        for name, digest in req["source_hashes"].items():
            assert checksum(base / "source" / name) == digest
    else:
        verify_sources(req["source_hashes"])
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == GPU
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / "plot-source.py")
    for file in ["validation.json", "config.json", "request.json", "status.json"]:
        shutil.copyfile(base / file, out / file)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    data = Path(req["data"])
    verify(data)
    assert checksum(data / "manifest.json") == req["data_manifest_sha256"]
    arrays = learner_arrays(data, "val_id")
    original = read(base / "validation.json")
    by_step = {r["update"]: r for r in original}
    paths = sorted(base.glob("recovery-*.pt")) + [base / "best-id-diagnostic.pt"]
    reports = []
    checkpoint_hashes = {}
    cache_bindings = {}
    if args.cached_history:
        cached = args.cached_history.resolve()
        cache_bindings[str(cached)] = checksum(cached)
        shutil.copyfile(cached, out / "cached-history.json")
        prior = read(cached.parent / "verification.json")
        assert prior["manifest_sha256"] == req["data_manifest_sha256"]
        expected = arrays["y"][:, 3:].numpy().astype(np.int16) + 1
        destination = out / "predictions"
        destination.mkdir()
        for item in read(cached):
            step = item["additional_update"]
            checkpoint = base / f"recovery-{step:06d}.pt"
            checkpoint_hashes[str(checkpoint)] = checksum(checkpoint)
            assert checkpoint_hashes[str(checkpoint)] == item["checkpoint_sha256"]
            soft = item["conditions"]["soft_program_soft_state"]
            assert soft["correct"] == by_step[step]["correct"]
            assert math.isclose(soft["loss"], by_step[step]["loss"], rel_tol=1e-6, abs_tol=1e-7)
            for mode in CONDITIONS:
                source = cached.parent / "baseline-predictions" / f"{step:06d}-{mode}.npz"
                cache_bindings[str(source)] = checksum(source)
                with np.load(source) as prediction:
                    matches = np.all(prediction["predictions"] == expected, axis=-1)
                    assert np.array_equal(matches, prediction["correct"])
                    assert np.array_equal(
                        prediction["ordered_episode_indices"], np.arange(len(expected))
                    )
                    assert int(matches.sum()) == item["conditions"][mode]["correct"]
                    assert matches.size == item["conditions"][mode]["queries"] == 15000
                shutil.copyfile(source, destination / source.name)
            reports.append({"update": step, **item})
        assert len(reports) == len({r["update"] for r in reports})
        write_json(out / "four-way-validation.json", sorted(reports, key=lambda r: r["update"]))
    else:
        with (ROOT / f"runs/.nli-{GPU}.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                text=True,
            )
            assert GPU not in apps, "GPU1 occupied"
            for path in paths:
                state = torch.load(path, map_location="cpu", weights_only=False)
                step = state["update"]
                checkpoint_hashes[str(path)] = checksum(path)
                assert state["data_manifest_sha256"] == req["data_manifest_sha256"]
                assert state["source_hashes"] == req["source_hashes"]
                if any(r["update"] == step for r in reports):
                    continue
                g, d = make_pair(
                    SymbolicConfig(**state["model_config"]), state["config"]["annealing"]
                )
                g.load_state_dict(state["producer"])
                d.load_state_dict(state["consumer"])
                g.cuda()
                d.cuda()
                assert (module_hash(g), module_hash(d)) == (
                    state["producer_hash"],
                    state["consumer_hash"],
                )
                temps = set_temperatures(g, d, state["config"]["annealing"], step)
                assert temps == state["runtime_temperatures"]
                result = evaluate_all(
                    g, d, arrays, 128, "cuda:0", output=out / "predictions" / f"{step:06d}"
                )
                soft = result["conditions"]["soft_program_soft_state"]
                assert soft["correct"] == by_step[step]["correct"]
                assert math.isclose(soft["loss"], by_step[step]["loss"], rel_tol=1e-6, abs_tol=1e-7)
                reports.append({"update": step, **result})
                write_json(
                    out / "four-way-validation.json", sorted(reports, key=lambda x: x["update"])
                )
                print(
                    json.dumps(
                        {
                            "update": step,
                            "accuracies": {
                                m: v["exact_accuracy"] for m, v in result["conditions"].items()
                            },
                        }
                    ),
                    flush=True,
                )
                del g, d, state
    reports.sort(key=lambda r: r["update"])
    for mode, condition in [
        ("soft_program_soft_state", "identity"),
        ("hard_program_soft_state", "hard_code"),
    ]:
        new = np.load(out / "predictions" / f"100000-{mode}.npz")
        old = np.load(base / "assessment" / f"val_id-{condition}.npz")
        assert all(np.array_equal(new[k], old[k]) for k in new.files)
    rows = []
    plt = use_headless()
    fig, ax = plt.subplots(figsize=(11, 6.5))
    colours = ["#0072B2", "#D55E00", "#009E73", "#9B3BA4"]
    labels = [
        "Soft program / soft state",
        "Hard program / soft state",
        "Soft program / hard state",
        "Hard program / hard state",
    ]
    for i, (mode, colour, label) in enumerate(zip(CONDITIONS, colours, labels)):
        values = original if i == 0 else reports
        steps = [r["update"] for r in values]
        scores = [
            100 * (r["exact_accuracy"] if i == 0 else r["conditions"][mode]["exact_accuracy"])
            for r in values
        ]
        ax.plot(
            np.array(steps) / 1000,
            scores,
            label=label,
            color=colour,
            lw=2,
            ls=["-", "--", "-", "--"][i],
            marker=[None, "o", "^", "s"][i],
            ms=5,
            markerfacecolor="none" if i in [1, 3] else colour,
        )
        for step, score in zip(steps, scores):
            rows.append(
                {
                    "update": step,
                    "condition": mode,
                    "exact_accuracy_percent": score,
                    "queries": 15000,
                }
            )
    best = max(original, key=lambda r: r["exact_accuracy"])
    ax.scatter(
        best["update"] / 1000, 100 * best["exact_accuracy"], color=colours[0], s=36, zorder=10
    )
    annotation_y = 96 if best["exact_accuracy"] < 0.95 else 85
    ax.annotate(
        f"Soft/soft peak: {100 * best['exact_accuracy']:.2f}% at {best['update'] // 1000}k",
        xy=(best["update"] / 1000, 100 * best["exact_accuracy"]),
        xytext=(55 if best["exact_accuracy"] >= 0.95 else 40, annotation_y),
        fontsize=10,
        arrowprops={"arrowstyle": "-", "color": colours[0]},
        color=colours[0],
    )
    ax.set(
        xlim=(0, 102),
        ylim=(-2, 104),
        xlabel="Training updates (thousands)",
        ylabel="Validation exact accuracy (%)",
    )
    ax.set_xticks(range(0, 101, 10))
    ax.set_yticks(range(0, 101, 10))
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    fig.subplots_adjust(top=0.85, bottom=0.18, left=0.08, right=0.98)
    schedule = req["config"]["annealing"]
    gs, ds = schedule["producer"], schedule["interpreter"]
    fig.text(
        0.5,
        0.89,
        f"Generator {gs['start']:g} → {gs['end']:g}; interpreter {ds['start']:g} → {ds['end']:g} • Exponential annealing over 100k updates",
        ha="center",
        fontsize=11,
    )
    extra_peak = (
        f" plus the {best['update'] // 1000}k peak"
        if best["update"] % 10000 and any(r["update"] == best["update"] for r in reports)
        else ""
    )
    fig.text(
        0.5,
        0.055,
        "5,000 validation episodes / 15,000 queries • Seed 0 • No validation noise\n"
        f"Soft/soft measured every 1k; other modes evaluated at saved 10k checkpoints{extra_peak}.\n"
        "Markers are measurements; connecting lines do not imply evaluations between saved checkpoints. Hard states project after each full transition.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    save_figure(
        fig,
        out / "four-validation-accuracies",
        title="Fresh 4×512 NLI — four validation accuracies over training",
        data=rows,
    )
    plt.close(fig)
    write_json(
        out / "verification.json",
        {
            "created_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "checkpoint_hashes": checkpoint_hashes,
            "evaluated_updates": [r["update"] for r in reports],
            "soft_metrics_reproduce_history": True,
            "final_soft_and_hard_program_arrays_match_original": True,
            "source_and_corpus_verified": True,
            "no_training_or_weight_changes": True,
            "gpu_used": None if args.cached_history else GPU,
            "reused_cache_bindings": cache_bindings,
            "final_scores": reports[-1]["conditions"],
            "plotted_rows": len(rows),
            "script_sha256": checksum(out / "plot-source.py"),
        },
    )


if __name__ == "__main__":
    main()
