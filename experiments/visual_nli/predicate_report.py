"""Descriptive symbol-response marginals; evaluator factors never enter neural fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def report(primary, hard, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    heatmaps = {}
    for channel, root in [("relaxed", primary), ("hard_forward", hard)]:
        cfg = read(root / "config.json")
        rr = read(root / "confirmation-bank/manifest.json")["rows"]
        _, unique = np.unique([r["goal"] for r in rr], return_index=True)
        for mode in cfg["modes"]:
            if mode not in ("shared", "slot_specific"):
                continue
            for seed in cfg["seeds"]:
                dest = root / "models" / f"{mode}-seed{seed}"
                a = np.load(dest / "predicate-responses.npz")
                response = a["responses"].mean(-1)
                cats = a["categories"]
                code = np.load(dest / "confirmation.npz")["hard_codes"][unique]
                stats = read(dest / "predicate-statistics.json")
                if mode == "shared":
                    weights = np.bincount(code.flatten(), minlength=16)[None] / code.size
                else:
                    weights = (
                        np.array([np.bincount(code[:, slot], minlength=16) for slot in range(4)])
                        / code.size
                    )
                assert abs(weights.sum() - 1) < 1e-12
                summary = {
                    "training_channel": channel,
                    "mode": mode,
                    "seed": seed,
                    "used_symbol_slots": int((weights > 0).sum()),
                    "shared_vocabulary": mode == "shared",
                }
                for key in (
                    "factor_0_r2",
                    "factor_1_r2",
                    "factor_2_r2",
                    "main_effect_r2",
                    "interaction_r2",
                ):
                    summary[key] = sum(weights[r["slot"], r["symbol"]] * r[key] for r in stats)
                all_response = a["responses"]
                between = all_response.mean(-1).var(-1)
                within = all_response.var(-1).mean(-1)
                fractions = np.divide(
                    within,
                    between + within,
                    out=np.zeros_like(within),
                    where=between + within > 1e-12,
                )
                summary["nuisance_variance_fraction"] = float((weights * fractions).sum())
                rows.append(summary)
                if mode == "shared" and seed == 0:
                    matrix = np.array(
                        [
                            [
                                response[0, symbol, cats[:, factor] == value].mean()
                                for factor in range(3)
                                for value in range(4)
                            ]
                            for symbol in range(16)
                        ]
                    )
                    matrix -= response[0].mean(-1)[:, None]
                    sd = response[0].std(-1)
                    matrix = np.divide(
                        matrix, sd[:, None], out=np.zeros_like(matrix), where=sd[:, None] > 1e-8
                    )
                    bysymbol = {r["symbol"]: r for r in stats}
                    order = sorted(
                        range(16),
                        key=lambda s: (
                            int(np.argmax([bysymbol[s][f"factor_{f}_r2"] for f in range(3)])),
                            int(np.argmax(matrix[s])),
                            s,
                        ),
                    )
                    heatmaps[channel] = {
                        "matrix": matrix[order],
                        "symbols": order,
                        "usage": weights[0, order],
                        "summary": summary,
                    }
    write_json(
        out / "predicate-summary.json",
        {
            "rows": rows,
            "scope": "Descriptive variance decomposition of gauge-centred learned candidate score, balanced64categories/8newnuisanceviews; usage weighting on512goalimages. Not supervised factor modules or proof of grammar.",
        },
    )
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharex=True)
    csv = []
    for ax, channel, title in zip(
        axes,
        ["relaxed", "hard_forward"],
        ["Relaxed training, shared seed0", "Hard-forward training, shared seed0"],
    ):
        h = heatmaps[channel]
        image = ax.imshow(h["matrix"], aspect="auto", vmin=-2, vmax=2, cmap="RdBu_r")
        ax.set_yticks(
            range(16),
            [f"Symbol {s} ({u * 100:.1f}%)" for s, u in zip(h["symbols"], h["usage"])],
            fontsize=7,
        )
        ax.set_xticks(range(12), [f"{f}{v}" for f in ["C", "Z", "S"] for v in range(4)], fontsize=8)
        ax.axvline(3.5, c="black", lw=0.8)
        ax.axvline(7.5, c="black", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Marginal factor value: colour C / size Z / shape S")
        ax.grid(False)
        for row, symbol in enumerate(h["symbols"]):
            for col, value in enumerate(h["matrix"][row]):
                csv.append(
                    {
                        "training_channel": channel,
                        "symbol": symbol,
                        "usage_fraction": h["usage"][row],
                        "factor": col // 4,
                        "value": col % 4,
                        "standardised_marginal_score": value,
                    }
                )
    fig.subplots_adjust(wspace=0.55, right=0.88, bottom=0.13)
    colourbar_axes = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(
        image,
        cax=colourbar_axes,
        label="Marginal score / within-symbol category SD",
    )
    save_figure(
        fig,
        out / "predicate-marginals",
        title="Learned response marginals, not assigned semantics; all16symbols shown, usage in parentheses",
        data=csv,
    )
    fig.savefig(out / "predicate-marginals.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--hard", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    report(a.primary, a.hard, a.output)


if __name__ == "__main__":
    main()
