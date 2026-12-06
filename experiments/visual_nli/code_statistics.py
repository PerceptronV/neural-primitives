"""Equal-goal-image code diversity and within-programme redundancy diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def entropy(counts):
    p = np.asarray(counts, dtype=float)
    p = p[p > 0]
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def report(roots, out):
    records = []
    for root in roots:
        cfg = read(root / "config.json")
        rr = read(root / "confirmation-bank/manifest.json")["rows"]
        _, unique = np.unique([r["goal"] for r in rr], return_index=True)
        assert len(unique) == 512
        for mode in cfg["modes"]:
            for seed in cfg["seeds"]:
                a = np.load(root / "models" / f"{mode}-seed{seed}" / "confirmation.npz")
                codes = a["hard_codes"][unique]
                counts = np.bincount(codes.flatten(), minlength=16)
                ordered = Counter(map(tuple, codes))
                bags = Counter(map(tuple, np.sort(codes, axis=1)))
                records.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "training_channel": "hard_forward"
                        if cfg.get("hard_forward")
                        else "relaxed",
                        "unique_ordered_codes": len(ordered),
                        "unique_bags": len(bags),
                        "ordered_entropy_bits": entropy(list(ordered.values())),
                        "bag_entropy_bits": entropy(list(bags.values())),
                        "slot_order_conditional_entropy_bits": entropy(list(ordered.values()))
                        - entropy(list(bags.values())),
                        "used_symbols": int((counts > 0).sum()),
                        "symbol_entropy_bits": entropy(counts),
                        "all_slots_equal_fraction": float((codes == codes[:, :1]).all(-1).mean()),
                        "mean_distinct_symbols_per_programme": float(
                            np.mean([len(set(c)) for c in codes])
                        ),
                        "mean_pairwise_slot_agreement": float(
                            np.mean(
                                [
                                    np.mean(codes[:, i] == codes[:, j])
                                    for i in range(4)
                                    for j in range(i + 1, 4)
                                ]
                            )
                        ),
                        "symbol_counts": counts.tolist(),
                    }
                )
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "code-statistics.json",
        {
            "rows": records,
            "scope": "Descriptive, equal weighting of 512 independent goal images. Label-free hard-code statistics; no fitted semantics or claim of information usefulness. Each whole-message programme length is four.",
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
    labels = ["Whole", "Pooled", "Shared", "Slot-specific", "Pooled STE", "Shared STE"]
    fields = [
        ("all_slots_equal_fraction", "All four symbols identical", 100),
        ("mean_distinct_symbols_per_programme", "Distinct symbols / programme", 1),
        ("slot_order_conditional_entropy_bits", "Slot-order information (bits)", 1),
    ]
    plt = use_headless()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (field, title, scale) in zip(axes, fields):
        for j, (mode, channel) in enumerate(keys):
            yy = [
                r[field] * scale
                for r in records
                if r["mode"] == mode and r["training_channel"] == channel
            ]
            ax.scatter(
                np.full(len(yy), j),
                yy,
                c="#009E73" if channel == "hard_forward" else "#0072B2",
                s=22,
            )
        ax.set_xticks(range(len(keys)), labels, rotation=35, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    csv = [{k: v for k, v in r.items() if k != "symbol_counts"} for r in records]
    save_figure(
        fig,
        out / "code-diversity",
        title="All three seeds; independent new goal images, equal weight per image; descriptive code statistics",
        data=csv,
    )
    fig.savefig(out / "code-diversity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--roots", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.roots, a.output)
