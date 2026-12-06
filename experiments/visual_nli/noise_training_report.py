"""All-seed adaptive noise-amplitude intervention, fixed hard-forward recipes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.visual_nli.code_statistics import entropy
from experiments.visual_nli.noise_strata import slot_js
from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def report(control, out):
    cfg = read(out / "config.json")
    baseline = read(control / "config.json")
    settings = [
        "modes",
        "seeds",
        "updates",
        "batch_size",
        "slots",
        "vocabulary",
        "learning_rate",
        "warmup_updates",
        "final_lr_ratio",
        "gradient_clip",
        "generator_temperature",
        "interpreter_temperature",
        "validation_interval",
        "checkpoint_interval",
        "hard_forward",
    ]
    for key in settings:
        assert cfg[key] == baseline[key], key
    assert cfg["gumbel_noise_scale"] == 0 and baseline.get("gumbel_noise_scale", 1) == 1
    records = []
    codes = []
    audits = []
    rr = read(out / "confirmation-bank/manifest.json")["rows"]
    _, ix = np.unique([r["goal"] for r in rr], return_index=True)
    for mode in cfg["modes"]:
        for seed in cfg["seeds"]:
            old = read(control / "models" / f"{mode}-seed{seed}" / "summary.json")
            new = read(out / "models" / f"{mode}-seed{seed}" / "summary.json")
            for key in [
                "initial_hashes",
                "noise_first64_sha256",
                "order_sha256",
                "updates",
                "parameters",
            ]:
                assert old[key] == new[key], key
            for step in range(0, 24001, 2000):
                a = torch.load(
                    control / "models" / f"{mode}-seed{seed}" / f"checkpoint-{step}.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                b = torch.load(
                    out / "models" / f"{mode}-seed{seed}" / f"checkpoint-{step}.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                assert torch.equal(a["noise_rng"], b["noise_rng"])
                assert torch.equal(
                    torch.as_tensor(a["sampler"]["order"]), torch.as_tensor(b["sampler"]["order"])
                )
                assert torch.equal(a["sampler"]["rng"], b["sampler"]["rng"])
                assert (
                    a["sampler"]["offset"] == b["sampler"]["offset"]
                    and a["order_sha256"] == b["order_sha256"]
                )
                if step:
                    assert {int(v["step"]) for v in b["optimiser"]["state"].values()} == {step}
            audits.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "all13_rng_sampler_checkpoints_equal": True,
                    "initial_parameters_equal": True,
                    "updates": 24000,
                }
            )
            for label, root in [("unit_noise", control), ("zero_noise", out)]:
                for partition in ["old_id", "old_ood", "bidirectional", "confirmation"]:
                    m = read(root / "models" / f"{mode}-seed{seed}" / f"{partition}.json")
                    for condition in ["hard", "soft", "no_code", "shuffle"]:
                        records.append(
                            {
                                "mode": mode,
                                "seed": seed,
                                "noise": label,
                                "partition": partition,
                                "condition": condition,
                                "accuracy": m[condition]["accuracy"],
                                "nll": m[condition]["nll"],
                            }
                        )
                with np.load(root / "models" / f"{mode}-seed{seed}" / "confirmation.npz") as a:
                    c = a["hard_codes"][ix]
                    q = a["soft_codes"][ix].astype(np.float64)
                counts = np.unique(c, axis=0, return_counts=True)[1]
                codes.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "noise": label,
                        "all_slots_equal_fraction": float(np.all(c == c[:, :1], axis=-1).mean()),
                        "mean_distinct_symbols": float(np.mean([len(set(x)) for x in c])),
                        "hard_code_entropy_bits": entropy(counts),
                        "slot_JS_bits": float(slot_js(q).mean()),
                        "unique_codes": len(counts),
                    }
                )
    paired = []
    for mode in cfg["modes"]:
        for partition in ["old_id", "old_ood", "bidirectional", "confirmation"]:
            for seed in cfg["seeds"]:
                values = {
                    r["noise"]: r["accuracy"]
                    for r in records
                    if r["mode"] == mode
                    and r["seed"] == seed
                    and r["partition"] == partition
                    and r["condition"] == "hard"
                }
                paired.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "partition": partition,
                        "zero_minus_unit_noise_hard_accuracy": values["zero_noise"]
                        - values["unit_noise"],
                    }
                )
    write_json(
        out / "noise-training-comparison.json",
        {
            "passed": True,
            "all_six_fixed_endpoints": True,
            "matched_settings": settings,
            "audits": audits,
            "rows": records,
            "code_statistics": codes,
            "paired_hard_accuracy": paired,
            "scope": "Adaptive noise-amplitude intervention: same hard-forward STE, normalisation, temperatures, seeds, full draw consumption and budgets. All failures retained. Three independent training seeds, no new fresh-D acquisitions. Tests contribution of training noise within these architectures, not novel noise-redundancy claim or grammar.",
        },
    )
    plt = use_headless()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, partition in zip(axes, ["old_id", "old_ood", "bidirectional", "confirmation"]):
        for j, mode in enumerate(cfg["modes"]):
            for seed in cfg["seeds"]:
                yy = [
                    next(
                        r["accuracy"] * 100
                        for r in records
                        if r["mode"] == mode
                        and r["seed"] == seed
                        and r["partition"] == partition
                        and r["condition"] == "hard"
                        and r["noise"] == n
                    )
                    for n in ["unit_noise", "zero_noise"]
                ]
                ax.plot(
                    [2 * j, 2 * j + 1],
                    yy,
                    "o-",
                    lw=0.9,
                    ms=4,
                    color=["#0072B2", "#E69F00", "#009E73"][seed],
                    label=f"Seed{seed}" if j == 0 else None,
                )
        ax.set_xticks(
            range(4),
            ["Shared\nnoise1", "Shared\nnoise0", "Pooled\nnoise1", "Pooled\nnoise0"],
            fontsize=8,
        )
        ax.set_ylim(0, 103)
        ax.set_title(partition)
        ax.set_ylabel("Hard-programme accuracy (%)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save_figure(
        fig,
        out / "noise-training-accuracy",
        title="Adaptive noise-amplitude intervention; connected points share seed, initial weights and data; all endpoints fixed at24k",
        data=records,
    )
    fig.savefig(out / "noise-training-accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, field, title, scale in zip(
        axes,
        ["all_slots_equal_fraction", "hard_code_entropy_bits", "slot_JS_bits"],
        [
            "All four MAP symbols identical (%)",
            "Hard code entropy (bits)",
            "Mean slot JS divergence (bits)",
        ],
        [100, 1, 1],
    ):
        for j, mode in enumerate(cfg["modes"]):
            for seed in cfg["seeds"]:
                yy = [
                    next(
                        r[field] * scale
                        for r in codes
                        if r["mode"] == mode and r["seed"] == seed and r["noise"] == n
                    )
                    for n in ["unit_noise", "zero_noise"]
                ]
                ax.plot(
                    [2 * j, 2 * j + 1],
                    yy,
                    "o-",
                    lw=0.9,
                    ms=4,
                    color=["#0072B2", "#E69F00", "#009E73"][seed],
                )
        ax.set_xticks(
            range(4),
            ["Shared\nnoise1", "Shared\nnoise0", "Pooled\nnoise1", "Pooled\nnoise0"],
            fontsize=8,
        )
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    save_figure(
        fig,
        out / "noise-training-repetition",
        title="Equal weight per512 independent goal images; allthree training seeds; no selection by outcome",
        data=codes,
    )
    fig.savefig(out / "noise-training-repetition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.control, a.output)
