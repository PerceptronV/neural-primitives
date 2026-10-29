"""Plot saved fixed-training-batch diagnostics without inference or retraining."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def extract(trace, cfg):
    expected = list(range(0, cfg["joint_updates"] + 1, cfg["diagnostic_interval"]))
    if [r["additional_update"] for r in trace] != expected:
        raise ValueError("Missing, duplicate or reordered diagnostic measurements")
    rows = []
    layers = []
    for row in trace:
        g = row["gradient_diagnostic"]
        if row["channel"] != "continuous" or not g["all_gradients_finite"]:
            raise ValueError("This plot requires finite continuous-channel diagnostics")
        norms = g["parameter_gradient_l2"]
        record = {
            "update": row["additional_update"],
            "task_ce_fixed_batch": g["loss"],
            "accuracy_fixed_gradient_batch": g["accuracy"],
            "gradient_batch_records": g["records"],
            "accuracy_fixed_large_set": row["training_probe_accuracy"],
            "large_set_records": row["record_count"],
            "encoder_gradient_l2": math.sqrt(
                sum(v * v for k, v in norms.items() if k.startswith("producer."))
            ),
            "decoder_gradient_l2": math.sqrt(
                sum(v * v for k, v in norms.items() if k.startswith("consumer."))
            ),
            "channel_gradient_l2": g["upstream_code_gradient_l2"],
            "learning_rate": row["learning_rate"],
            "channel_abs_max": g["channel_abs_max"],
        }
        if not all(math.isfinite(v) for v in record.values()) or any(v < 0 for v in norms.values()):
            raise ValueError("Invalid logged measurement")
        rows.append(record)
        for name, value in norms.items():
            layers.append(
                {"update": row["additional_update"], "parameter": name, "gradient_l2": value}
            )
    return rows, layers


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Training worker directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.run / "training-code-usage.json"
    source_hash = digest(source)
    cfg = json.loads((args.run / "config.json").read_text())
    trace = json.loads(source.read_text())
    rows, layers = extract(trace, cfg)
    x = np.array([r["update"] for r in rows])
    values = lambda k: np.array([r[k] for r in rows])
    args.output.mkdir(parents=True, exist_ok=False)
    plt = use_headless()
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, layout="constrained")
    ax = axes[0, 0]
    ax.plot(x, values("task_ce_fixed_batch"), color="#2563eb", marker=".", ms=4)
    ax.set_yscale("log")
    ax.set_ylabel("Task cross-entropy (log scale)")
    ax.set_title("Loss on the same 128 training examples")
    ax.annotate(
        "Small rebound; accuracy stays 100%",
        xy=(18000, values("task_ce_fixed_batch")[36]),
        xytext=(10200, 0.0004),
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "#555"},
    )
    ax = axes[0, 1]
    ax.plot(
        x,
        100 * values("accuracy_fixed_large_set"),
        label="Fixed 1,120-example set",
        color="#0f766e",
        lw=2,
    )
    ax.plot(
        x,
        100 * values("accuracy_fixed_gradient_batch"),
        label="Fixed 128-example batch",
        color="#c2410c",
        ls="--",
        lw=1.5,
    )
    ax.set_ylabel("Training accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Training accuracy reaches its ceiling")
    ax.legend(loc="lower right", fontsize=9)
    ax = axes[1, 0]
    for key, label, colour in [
        ("encoder_gradient_l2", "Encoder parameters", "#2563eb"),
        ("decoder_gradient_l2", "Decoder parameters", "#c2410c"),
        ("channel_gradient_l2", "Continuous channel values", "#7c3aed"),
    ]:
        ax.plot(x, values(key), label=label, color=colour, marker=".", ms=3, lw=1.5)
    ax.set_yscale("log")
    ax.set_ylabel(r"Raw diagnostic gradient $L_2$ norm (log)")
    ax.set_title("Task gradients before clipping / Adam")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1, 1]
    ax.plot(x, values("learning_rate"), color="#0f766e", lw=2)
    ax.set_ylabel("Adam learning rate")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.set_title("600-step warmup, then cosine decay")
    for ax in axes.flat:
        ax.axvline(6500, color="#777", alpha=0.45, ls=":", lw=1)
        ax.set_xlim(0, cfg["joint_updates"])
        ax.set_xticks(
            [0, 4000, 8000, 12000, 16000, 20000, 24000],
            ["0", "4k", "8k", "12k", "16k", "20k", "24k"],
        )
        ax.grid(True, which="major", alpha=0.22)
    for ax in axes[1]:
        ax.set_xlabel("Optimiser updates; recorded every 500")
    title = "Continuous128 grid3, seed 0 — saved fixed-training diagnostics"
    save_figure(fig, args.output / "training-gradients.pdf", title=title, data=rows)
    fig.savefig(args.output / "training-gradients.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # Keep every parameter's norm available, so aggregate norms do not hide layers.
    names = sorted(trace[0]["gradient_diagnostic"]["parameter_gradient_l2"])
    matrix = np.array(
        [[r["gradient_diagnostic"]["parameter_gradient_l2"][n] for r in trace] for n in names]
    )
    positive = matrix > 0
    fig, ax = plt.subplots(figsize=(12, 8), layout="constrained")
    masked = np.ma.masked_where(~positive, np.log10(np.where(positive, matrix, 1)))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_yticks(
        range(len(names)),
        [n.replace("producer.", "encoder.").replace("consumer.", "decoder.") for n in names],
        fontsize=8,
    )
    ax.set_xticks(list(range(0, len(x), 8)), [f"{v // 1000}k" for v in x[::8]])
    ax.set_xlabel("Optimiser updates; each column is a saved diagnostic")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=r"$\log_{10}$ raw parameter gradient norm; grey = exact zero")
    save_figure(
        fig,
        args.output / "parameter-gradients.pdf",
        title="Every parameter tensor: fixed-batch task gradients before clipping",
        data=layers,
    )
    fig.savefig(args.output / "parameter-gradients.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    stable = next(
        r["update"]
        for i, r in enumerate(rows)
        if all(
            t["accuracy_fixed_gradient_batch"] == t["accuracy_fixed_large_set"] == 1
            for t in rows[i:]
        )
    )
    peaks = {
        key: max(rows, key=lambda r: r[key])
        for key in [
            "task_ce_fixed_batch",
            "encoder_gradient_l2",
            "decoder_gradient_l2",
            "channel_gradient_l2",
        ]
    }
    summary = {
        "run": str(args.run.resolve()),
        "source_sha256": source_hash,
        "script_sha256": digest(Path(__file__)),
        "rows": len(rows),
        "seed": cfg["seed"],
        "diagnostic_seed": cfg["diagnostic_seed"],
        "all_finite": True,
        "both_fixed_sets_perfect_from_update": stable,
        "initial": rows[0],
        "final": rows[-1],
        "peaks": peaks,
        "minimum_loss": min(rows, key=lambda r: r["task_ce_fixed_batch"]),
        "exact_zero_parameter_norms": int((matrix == 0).sum()),
        "snapshots": [r for r in rows if r["update"] in [4000, 6500, 17500, 18000, 24000]],
        "scope": "Saved fixed training batches, every500 updates; raw task gradients before clipping/Adam, not per-update minibatch gradients or optimiser steps. No OOD curve exists here.",
        "inference_performed": False,
        "training_launched": False,
    }
    assert digest(source) == source_hash
    write_json(args.output / "summary.json", summary)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in [
                    "rows",
                    "both_fixed_sets_perfect_from_update",
                    "final",
                    "exact_zero_parameter_norms",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
