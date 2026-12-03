"""Prospectively specified repeated-MAP stratification and soft-slot similarity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def slot_js(q):
    values = []
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = q[:, i], q[:, j]
            m = (a + b) / 2
            values.append(
                0.5
                * np.sum(
                    a * np.log2(np.clip(a / m, 1e-30, None))
                    + b * np.log2(np.clip(b / m, 1e-30, None)),
                    axis=-1,
                )
            )
    return np.mean(values, axis=0)


def report(roots, out):
    request = read(out / "request.json")
    records = []
    similarity = []
    manifest = read(roots[0] / "confirmation-bank/manifest.json")
    rr = manifest["rows"]
    goals, indices = np.unique([r["goal"] for r in rr], return_index=True)
    with np.load(out / "paired-noise.npz") as z:
        assert np.array_equal(goals, z["goals"])
        clusters = z["clusters"]
    bs = np.random.default_rng(request["bootstrap_seed"]).integers(
        0, 64, (request["bootstrap_replicates"], 64)
    )
    for root in roots:
        cfg = read(root / "config.json")
        channel = "hard_forward" if cfg.get("hard_forward") else "relaxed"
        for mode in cfg["modes"]:
            for seed in cfg["seeds"]:
                name = f"{channel}-{mode}-seed{seed}"
                with np.load(root / "models" / f"{mode}-seed{seed}" / "confirmation.npz") as a:
                    codes = a["hard_codes"][indices]
                    q = a["soft_codes"][indices].astype(np.float64)
                repeated = np.all(codes == codes[:, :1], axis=-1)
                # q is softmax(logits / .5), so normalised sqrt(q) is softmax(logits).
                sampling = np.sqrt(q)
                sampling /= sampling.sum(-1, keepdims=True)
                js = slot_js(q)
                sampling_js = slot_js(sampling)
                similarity.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "training_channel": channel,
                        "mean_slot_js_bits_tau_half": float(js.mean()),
                        "mean_slot_js_bits_sampling_tau_one": float(sampling_js.mean()),
                        "mean_slot_js_bits_repeated_MAP": float(js[repeated].mean())
                        if repeated.any()
                        else None,
                        "repeated_MAP_fraction": float(repeated.mean()),
                        "all_slot_distributions_equal_at_1e_minus6_fraction": float(
                            (np.max(np.abs(q - q[:, :1]), axis=(1, 2)) < 1e-6).mean()
                        ),
                    }
                )
                with np.load(out / f"{name}.npz") as a:
                    correct = a["predicted"] == a["target"][None, None]
                # Average eight paired noise draws and the same two boards per goal.
                goal_accuracy = correct.mean(axis=(1, 3))
                for group, mask in [
                    ("all", np.ones(512, dtype=bool)),
                    ("repeated_MAP", repeated),
                    ("nonrepeated_MAP", ~repeated),
                ]:
                    count = np.array([np.sum(mask & (clusters == c)) for c in range(64)])
                    row = {
                        "mode": mode,
                        "seed": seed,
                        "training_channel": channel,
                        "stratum": group,
                        "goals": int(mask.sum()),
                        "represented_categories": int((count > 0).sum()),
                    }
                    if mask.any():
                        for ci, condition in enumerate(request["conditions"]):
                            row[condition + "_accuracy"] = float(goal_accuracy[ci, mask].mean())
                        delta = goal_accuracy[3] - goal_accuracy[1]
                        numerator = np.array(
                            [delta[mask & (clusters == c)].sum() for c in range(64)]
                        )
                        denominator = count[bs].sum(1)
                        valid = denominator > 0
                        sampled = numerator[bs[valid]].sum(1) / denominator[valid]
                        row.update(
                            noisy_hard_minus_MAP=float(delta[mask].mean()),
                            category_bootstrap_low=float(np.quantile(sampled, 0.025)),
                            category_bootstrap_high=float(np.quantile(sampled, 0.975)),
                            valid_bootstrap_replicates=int(valid.sum()),
                        )
                    else:
                        row.update(
                            noisy_hard_minus_MAP=None,
                            category_bootstrap_low=None,
                            category_bootstrap_high=None,
                            valid_bootstrap_replicates=0,
                        )
                    records.append(row)
    write_json(
        out / "repeated-map-strata.json",
        {
            "passed": True,
            "rows": records,
            "slot_similarity": similarity,
            "scope": "Strata were specified before inspecting noisy validation outcomes. Repeated MAP means all four modal symbols identical, not identical probabilities. Paired category bootstrap retains within-category views/boards/draws; zero-denominator replicates counted and excluded. Conditional diagnostics, no causal training claim.",
        },
    )
    keys = [
        ("whole", "relaxed"),
        ("pooled", "relaxed"),
        ("shared", "relaxed"),
        ("slot_specific", "relaxed"),
        ("pooled", "hard_forward"),
        ("shared", "hard_forward"),
    ]
    plt = use_headless()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, group in zip(axes, ["all", "repeated_MAP", "nonrepeated_MAP"]):
        for j, (mode, channel) in enumerate(keys):
            for r in records:
                if (
                    r["mode"] == mode
                    and r["training_channel"] == channel
                    and r["stratum"] == group
                    and r["goals"]
                ):
                    ax.scatter(
                        j + (r["seed"] - 1) * 0.12,
                        100 * r["noisy_hard_minus_MAP"],
                        color="#009E73" if channel == "hard_forward" else "#0072B2",
                        s=23,
                    )
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(
            range(6),
            ["Whole", "Pooled", "Shared", "Slot-specific", "Pooled STE", "Shared STE"],
            rotation=35,
            ha="right",
            fontsize=8,
        )
        ax.set_title(group.replace("_", " "))
        ax.set_ylabel("Noisy hard − MAP accuracy (pp)")
    fig.tight_layout()
    save_figure(
        fig,
        out / "noise-repeated-map",
        title="Each point is one G training seed; strata depend only on its pre-outcome MAP code; no missing-stratum points invented",
        data=records,
    )
    fig.savefig(out / "noise-repeated-map.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, field, title in zip(
        axes,
        ["mean_slot_js_bits_tau_half", "mean_slot_js_bits_sampling_tau_one"],
        [
            "Noiseless soft programmes (temperature 0.5)",
            "Gumbel categorical probabilities (temperature 1)",
        ],
    ):
        for j, (mode, channel) in enumerate(keys):
            values = [
                r[field]
                for r in similarity
                if r["mode"] == mode and r["training_channel"] == channel
            ]
            ax.scatter(
                np.full(3, j),
                values,
                color="#009E73" if channel == "hard_forward" else "#0072B2",
                s=25,
            )
        ax.set_xticks(
            range(6),
            ["Whole", "Pooled", "Shared", "Slot-specific", "Pooled STE", "Shared STE"],
            rotation=35,
            ha="right",
            fontsize=8,
        )
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("Mean pairwise slot JS divergence (bits)")
        ax.set_ylim(0, 1)
    fig.tight_layout()
    save_figure(
        fig,
        out / "slot-distribution-similarity",
        title="Zero means identical slot distributions; each point is one training seed, 512 equal-weight new goal images",
        data=similarity,
    )
    fig.savefig(out / "slot-distribution-similarity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--roots", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.roots, a.output)
