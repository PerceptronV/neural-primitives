"""Matched adaptive hard-forward versus relaxed training; all six fixed endpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def report(primary, pooled, hard, out):
    out.mkdir(parents=True, exist_ok=True)
    csv = []
    paired = {}
    for mode in ["shared", "pooled"]:
        base = primary if mode == "shared" else pooled
        paired[mode] = {}
        for seed in range(3):
            old = read(base / "models" / f"{mode}-seed{seed}" / "summary.json")
            new = read(hard / "models" / f"{mode}-seed{seed}" / "summary.json")
            for key in ["initial_hashes", "order_sha256", "noise_first64_sha256", "parameters"]:
                assert old[key] == new[key]
            assert old["updates"] == new["updates"] == 24000
            for channel, root in [("relaxed", base), ("hard_forward", hard)]:
                for partition in ["old_id", "old_ood", "bidirectional", "confirmation"]:
                    m = read(root / "models" / f"{mode}-seed{seed}" / f"{partition}.json")
                    for condition in ["hard", "soft"]:
                        csv.append(
                            {
                                "mode": mode,
                                "seed": seed,
                                "training_channel": channel,
                                "partition": partition,
                                "validation_channel": condition,
                                "accuracy": m[condition]["accuracy"],
                                "nll": m[condition]["nll"],
                            }
                        )
        for partition in ["old_id", "old_ood", "bidirectional", "confirmation"]:
            delta = [
                next(
                    r["accuracy"]
                    for r in csv
                    if r["mode"] == mode
                    and r["seed"] == s
                    and r["partition"] == partition
                    and r["training_channel"] == "hard_forward"
                    and r["validation_channel"] == "hard"
                )
                - next(
                    r["accuracy"]
                    for r in csv
                    if r["mode"] == mode
                    and r["seed"] == s
                    and r["partition"] == partition
                    and r["training_channel"] == "relaxed"
                    and r["validation_channel"] == "hard"
                )
                for s in range(3)
            ]
            paired[mode][partition] = {
                "hard_forward_minus_relaxed_mean": float(np.mean(delta)),
                "paired_seed_differences": delta,
            }
    plt = use_headless()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    settings = [
        ("shared", "relaxed"),
        ("shared", "hard_forward"),
        ("pooled", "relaxed"),
        ("pooled", "hard_forward"),
    ]
    for ax, partition in zip(axes, ["old_id", "old_ood", "bidirectional", "confirmation"]):
        for j, (mode, channel) in enumerate(settings):
            for off, condition, marker in [(-0.06, "hard", "o"), (0.06, "soft", "x")]:
                values = [
                    r["accuracy"] * 100
                    for r in csv
                    if r["mode"] == mode
                    and r["training_channel"] == channel
                    and r["partition"] == partition
                    and r["validation_channel"] == condition
                ]
                ax.scatter(
                    np.full(3, j + off),
                    values,
                    c="#009E73" if channel == "hard_forward" else "#0072B2",
                    marker=marker,
                    label=condition if j == 0 else None,
                )
        ax.set_xticks(
            range(4),
            ["Shared\nrelaxed", "Shared\nSTE", "Pooled\nrelaxed", "Pooled\nSTE"],
            fontsize=8,
        )
        ax.set_ylim(0, 103)
        ax.set_title(partition)
        ax.set_ylabel("Accuracy (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        out / "hard-forward-followup",
        title="Adaptive matched follow-up: exact categorical training forward, same relaxed backward/noise/schedule; all3seeds",
        data=csv,
    )
    fig.savefig(out / "hard-forward-followup.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_json(
        out / "hard-forward-followup.json",
        {
            "passed": True,
            "paired_initialisation_sampling_first64_noise": True,
            "all_six_adaptive_endpoints": True,
            "only_intended_recipe_change": "Hard categorical programme forward; same relaxed softmax backward",
            "temperature_note": "At fixed logits/Gumbel draws, temperature changes the relaxed derivative, not the hard sampled argmax",
            "paired": paired,
            "rows": csv,
            "scope": "Adaptive follow-up prompted by the first shared seed0 soft-hard deployment gap; not preregistered before all observations",
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--pooled", type=Path, required=True)
    ap.add_argument("--hard", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    report(a.primary, a.pooled, a.hard, a.output)


if __name__ == "__main__":
    main()
