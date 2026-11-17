"""Four-model NLI PDF: matched validation projections and per-value NLL histories."""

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
from matplotlib.lines import Line2D

from experiments.nli_paper_control.data import checksum, learner_arrays, verify
from experiments.nli_paper_control.hardening import CONDITIONS, evaluate_all
from experiments.nli_paper_control.model import make_pair, set_temperatures
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.models.symbolic import SymbolicConfig

ROOT = Path(__file__).resolve().parents[1]
GPU = "GPU-56feab46-0cb2-c004-f96d-cbf569729df0"
NAMES = ["program_hardening", "state_hardening", "all_hardening"]
MODES = list(CONDITIONS)
COLOURS = ["#0072B2", "#D55E00", "#009E73", "#9B3BA4"]
LABELS = [
    "Soft program / soft state",
    "Hard program / soft state",
    "Soft program / hard state",
    "Hard program / hard state",
]


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / "plot-source.py")
    base = ROOT / "runs/nli-paper-gumbel-20261103-v2/training"
    root = ROOT / "runs/nli-hardening-factorial-20261116-v1"
    campaign = root / "campaign-v2"
    data = ROOT / "runs/nli-paper-control-20261103-v1/dataset"
    captured = {}
    bindings = {}
    final = {}
    for name, folder in [("baseline", base), *[(n, campaign / n) for n in NAMES]]:
        status = read(folder / "status.json")
        assert status["status"] == "complete"
        if name != "baseline":
            assert read(folder / "exit.json")["exit_code"] == 0
            assert status["additional_update"] == 100000
            assert checksum(folder / "checkpoint.pt") == status["checkpoint_sha256"]
        saved = out / "source-records" / name
        saved.mkdir(parents=True)
        for filename in ["validation.json", "progress.jsonl", "config.json", "status.json"]:
            shutil.copyfile(folder / filename, saved / filename)
            bindings[str(folder / filename)] = checksum(saved / filename)
        captured[name] = {
            "val": read(saved / "validation.json"),
            "train": [
                json.loads(line) for line in (saved / "progress.jsonl").read_text().splitlines()
            ],
            "config": read(saved / "config.json"),
        }
        if name != "baseline":
            final[name] = captured[name]["val"][-1]
    # Fill historical baseline hard-mode measurements using saved models only.
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == GPU
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    verify(data)
    manifest_hash = checksum(data / "manifest.json")
    arrays = learner_arrays(data, "val_id")
    assert arrays["x"].shape == (5000, 6, 20)
    historical = []
    with (ROOT / f"runs/.nli-{GPU}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True
        )
        assert GPU not in apps, "GPU1 occupied; refuse contention"
        for path in sorted(base.glob("recovery-*.pt")):
            state = torch.load(path, map_location="cpu", weights_only=False)
            step = state["update"]
            assert state["data_manifest_sha256"] == manifest_hash
            for name, digest in state["source_hashes"].items():
                assert checksum(base / "source" / name) == digest
                if name.endswith(".py") and name != "experiments/nli_paper_control/run.py":
                    assert checksum(ROOT / name) == digest
            generator, interpreter = make_pair(
                SymbolicConfig(**state["model_config"]), state["config"]["annealing"]
            )
            generator.load_state_dict(state["producer"])
            interpreter.load_state_dict(state["consumer"])
            generator.cuda()
            interpreter.cuda()
            assert (module_hash(generator), module_hash(interpreter)) == (
                state["producer_hash"],
                state["consumer_hash"],
            )
            set_temperatures(generator, interpreter, state["config"]["annealing"], step)
            report = evaluate_all(
                generator,
                interpreter,
                arrays,
                128,
                "cuda:0",
                output=out / "baseline-predictions" / f"{step:06d}",
            )
            original = next(v for v in captured["baseline"]["val"] if v["update"] == step)
            soft = report["conditions"]["soft_program_soft_state"]
            assert soft["correct"] == original["correct"]
            assert math.isclose(soft["loss"], original["loss"], rel_tol=1e-6, abs_tol=1e-7)
            report.update(additional_update=step, checkpoint_sha256=checksum(path))
            historical.append(report)
            write_json(out / "baseline-four-way-history.json", historical)
            print(
                json.dumps(
                    {
                        "baseline_checkpoint": step,
                        "accuracies": {
                            k: v["exact_accuracy"] for k, v in report["conditions"].items()
                        },
                    }
                ),
                flush=True,
            )
            del generator, interpreter, state
    for mode in MODES:
        a = np.load(out / "baseline-predictions" / f"100000-{mode}.npz")
        b = np.load(root / "baseline-v3/validation-arrays" / f"000000-{mode}.npz")
        assert all(np.array_equal(a[k], b[k]) for k in a.files)
    final["baseline"] = historical[-1]
    write_json(out / "final-validation.json", final)
    rows = []

    def record(model, metric, step, value, total):
        rows.append(
            {
                "model": model,
                "metric": metric,
                "phase_update": step,
                "total_update": total,
                "value": value,
                "unit": "percent" if metric in MODES else "nats_per_output_value",
            }
        )

    plt = use_headless()
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10})
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.8))
    titles = [
        "Original baseline: final temperatures 0.5 / 0.5",
        "Program-hardening: generator 0.5 → 0.1; interpreter 0.5",
        "State-hardening: generator 0.5; interpreter 0.5 → 0.1",
        "All-hardening: generator and interpreter 0.5 → 0.1",
    ]
    for ax, model, title in zip(axes.flat, ["baseline", *NAMES], titles):
        series = captured[model]
        baseline = model == "baseline"
        offset = 0 if baseline else 100000
        xkey = "update" if baseline else "additional_update"
        # Each panel shows one phase; baseline is the original phase, others the continuations.
        nll = ax.twinx()
        nll.grid(False)
        nll.spines["right"].set_visible(True)
        nll.set_yscale("log")
        nll.set_ylim(0.002, 10)
        nll.set_yticks(
            [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10],
            ["0.003", "0.01", "0.03", "0.1", "0.3", "1", "3", "10"],
        )
        nll.set_ylabel("NLL per output value (nats; log scale)", color="#4B4B4B")
        nll.tick_params(axis="y", colors="#4B4B4B")
        train = series["train"]
        xs = [v[xkey] / 1000 for v in train]
        ys = [v["nll"] / 20 for v in train]
        nll.plot(xs, ys, color="#B7B7B7", lw=0.65, alpha=0.9, zorder=1)
        for v, y in zip(train, ys):
            record(model, "training_nll", v[xkey], y, v[xkey] + offset)
        val = series["val"]
        xs = [v[xkey] / 1000 for v in val]
        ys = [v["loss"] if baseline else v["conditions"][MODES[0]]["loss"] for v in val]
        nll.plot(xs, ys, color="#171717", ls=":", lw=1.7, zorder=2)
        for v, y in zip(val, ys):
            record(model, "validation_nll_soft_soft", v[xkey], y, v[xkey] + offset)
        ax.set_zorder(nll.get_zorder() + 1)
        ax.patch.set_visible(False)
        for i, (mode, colour) in enumerate(zip(MODES, COLOURS)):
            points = historical if baseline and i > 0 else val
            px = [v["additional_update"] if baseline and i > 0 else v[xkey] for v in points]
            py = [
                100
                * (
                    v["exact_accuracy"]
                    if baseline and i == 0
                    else v["conditions"][mode]["exact_accuracy"]
                )
                for v in points
            ]
            style = "--" if i == 3 else "-"
            ax.plot(
                np.array(px) / 1000,
                py,
                color=colour,
                lw=1.65,
                ls=style,
                marker="s" if i == 3 else ("o" if baseline and i > 0 else None),
                markevery=1 if baseline else 5,
                ms=3,
                mfc="none" if i == 3 else colour,
                zorder=5 + i,
            )
            ax.scatter(px[-1] / 1000, py[-1], color=colour, s=14, zorder=10)
            for step, y in zip(px, py):
                record(model, mode, step, y, step + offset)
        ax.set(
            xlim=(0, 102),
            ylim=(-2, 103),
            ylabel="Validation exact accuracy (%)",
            title=title,
            xlabel="Original training updates (thousands)"
            if baseline
            else "Additional training updates (thousands; starts at total 100k)",
        )
        ax.set_xticks(range(0, 101, 20))
        ax.set_yticks(range(0, 101, 20))
        scores = " / ".join(
            f"{final[model]['conditions'][m]['exact_accuracy'] * 100:.1f}" for m in MODES
        )
        note = "Final accuracies (SS / HS / SH / HH): " + scores + "%"
        if baseline:
            note += (
                "\nHard-mode curves measured every 10k; original temperatures 8 / 2 → 0.5 / 0.5."
            )
        else:
            note += "\nAll four modes measured every 1k; all 100k additional updates complete."
        ax.text(
            0.02,
            0.035,
            note,
            transform=ax.transAxes,
            fontsize=8.4,
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "#DDDDDD", "alpha": 0.94, "pad": 4},
        )
    handles = [
        Line2D([0], [0], color=c, lw=2, ls="--" if i == 3 else "-", label=l)
        for i, (c, l) in enumerate(zip(COLOURS, LABELS))
    ]
    handles += [
        Line2D([0], [0], color="#B7B7B7", lw=1.5, label="Training NLL (Gumbel noise)"),
        Line2D(
            [0],
            [0],
            color="#171717",
            lw=1.7,
            ls=":",
            label="Validation NLL (soft program / soft state)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.subplots_adjust(top=0.85, bottom=0.12, left=0.065, right=0.94, wspace=0.31, hspace=0.39)
    fig.text(
        0.5,
        0.035,
        "4 slots × 512 symbols • Seed 0 • 5,000 validation episodes / 15,000 queries per condition • Raw logged curves; no smoothing\n"
        "NLL excludes the reuse penalty; training sequence NLL is divided by 20. Validation uses no Gumbel noise.\n"
        "Baseline ends at 100k total updates; continuations end at 200k. No fixed-temperature continuation was run.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#444444",
    )
    pdf = save_figure(
        fig,
        out / "nli-four-models",
        title="NLI hardening factorial — completed training and four-way validation",
        data=rows,
    )
    fig.savefig(out / "preview.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    write_json(
        out / "verification.json",
        {
            "created_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "bindings": bindings,
            "manifest_sha256": manifest_hash,
            "baseline_checkpoints": len(historical),
            "baseline_soft_metrics_reproduce_history": True,
            "baseline_final_four_arrays_exact": True,
            "all_continuations_complete": True,
            "no_training_or_weights_modified": True,
            "gpu_used": GPU,
            "plotted_rows": len(rows),
            "pdf": str(pdf),
            "script_sha256": checksum(out / "plot-source.py"),
        },
    )
    print(str(pdf), flush=True)


if __name__ == "__main__":
    main()
