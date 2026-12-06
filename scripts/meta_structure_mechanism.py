"""Matched early/late acquisition and finite NLL-floor decomposition across two parents."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--parent0", type=Path, required=True)
    ap.add_argument("--parent1", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    out = a.output
    out.mkdir(exist_ok=False, parents=True)
    arms = ["original", "meta", "anchored_meta", "anchor"]
    titles = ["Parent", "Meta", "Meta + anchor", "Anchor"]
    colours = ["#555555", "#bd5b37", "#367ca5", "#4c8b75"]
    records, contrasts, bindings = [], [], []
    for parent, folder in enumerate([a.parent0, a.parent1]):
        verification = read(folder / "verification.json")
        assert verification["passed"] and not verification["include_incomplete"]
        ledger = read(folder / "learner-ledger.json")
        assert all(r["stage"] == "complete" and r["included"] for r in ledger)
        rows = list(csv.DictReader((folder / "nll-decomposition.csv").open()))
        bindings.append(
            {
                "parent_seed": parent,
                "verification_sha256": digest(folder / "verification.json"),
                "csv_sha256": digest(folder / "nll-decomposition.csv"),
            }
        )
        for row in rows:
            row["parent_seed"] = parent
            row["arm"] = (
                row["condition"].rsplit("_", 1)[0] if row["condition"] != "original" else "original"
            )
            for key in ["updates", "consumer_seed", "examples_seen"]:
                row[key] = int(row[key])
            for key in [
                "nll",
                "accuracy",
                "empirical_entropy_floor_nats",
                "excess_nll",
                "initial_nll",
                "nll_improvement_from_initial",
            ]:
                row[key] = float(row[key])
            records.append(row)
        for split in ["old_id", "old_ood", "bidirectional"]:
            for age in [32, 16384]:
                for arm in arms[1:]:
                    for seed in [3100, 3101, 3102]:
                        base = [
                            r
                            for r in records
                            if r["parent_seed"] == parent
                            and r["evaluation"] == split
                            and r["updates"] == age
                            and r["consumer_seed"] == seed
                            and r["arm"] == "original"
                        ]
                        active = [
                            r
                            for r in records
                            if r["parent_seed"] == parent
                            and r["evaluation"] == split
                            and r["updates"] == age
                            and r["consumer_seed"] == seed
                            and r["arm"] == arm
                        ]
                        assert len(base) == 1 and len(active) == (2 if parent == 0 else 1)
                        values = {
                            metric: float(np.mean([r[metric] for r in active])) - base[0][metric]
                            for metric in [
                                "accuracy",
                                "nll",
                                "empirical_entropy_floor_nats",
                                "excess_nll",
                                "nll_improvement_from_initial",
                            ]
                        }
                        assert (
                            abs(
                                values["nll"]
                                - values["empirical_entropy_floor_nats"]
                                - values["excess_nll"]
                            )
                            < 1e-10
                        )
                        contrasts.append(
                            {
                                "parent_seed": parent,
                                "evaluation": split,
                                "updates": age,
                                "consumer_seed": seed,
                                "arm": arm,
                                **values,
                            }
                        )
    plt = use_headless()
    figure_paths = []
    for split in ["old_id", "old_ood", "bidirectional"]:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.3))
        for parent in [0, 1]:
            for i, arm in enumerate(arms):
                selected = [
                    r
                    for r in records
                    if r["parent_seed"] == parent and r["evaluation"] == split and r["arm"] == arm
                ]
                for col, metric in [(0, "nll"), (1, "accuracy")]:
                    ax = axes[parent, col]
                    for age, marker, offset in [(32, "o", -0.13), (16384, "s", 0.13)]:
                        rr = [r for r in selected if r["updates"] == age]
                        points = [
                            np.mean([r[metric] for r in rr if r["consumer_seed"] == seed])
                            * (100 if metric == "accuracy" else 1)
                            for seed in [3100, 3101, 3102]
                        ]
                        ax.scatter(
                            np.full(3, i + offset),
                            points,
                            color=colours[i],
                            marker=marker,
                            s=28,
                            facecolors="none" if age == 32 else colours[i],
                            label=f"{age:,} updates" if i == 0 else None,
                        )
                        ax.plot(
                            [i + offset - 0.07, i + offset + 0.07],
                            [np.mean(points)] * 2,
                            color=colours[i],
                            linewidth=2,
                        )
                    ax.set_xticks(range(4), titles, rotation=20, ha="right")
                    ax.set_ylabel("NLL (nats)" if metric == "nll" else "Accuracy (%)")
                    ax.set_title(
                        f"Parent seed {parent}: {'NLL' if metric == 'nll' else 'accuracy'}"
                    )
                    ax.grid(axis="y", alpha=0.2)
                ax = axes[parent, 2]
                late = [r for r in selected if r["updates"] == 16384]
                floor = np.mean([r["empirical_entropy_floor_nats"] for r in late])
                excess = np.mean([r["excess_nll"] for r in late])
                ax.bar(
                    i, floor, color="#bd5b37", label="Empirical entropy floor" if i == 0 else None
                )
                ax.bar(
                    i,
                    excess,
                    bottom=floor,
                    color="#367ca5",
                    alpha=0.8,
                    label="NLL above floor" if i == 0 else None,
                )
                per_d = [
                    np.mean([r["nll"] for r in late if r["consumer_seed"] == seed])
                    for seed in [3100, 3101, 3102]
                ]
                ax.scatter(np.full(3, i), per_d, color="black", s=12)
                ax.set_xticks(range(4), titles, rotation=20, ha="right")
                ax.set_ylabel("NLL (nats)")
                ax.set_title(f"Parent seed {parent}: final NLL")
                ax.grid(axis="y", alpha=0.2)
            axes[parent, 0].legend(fontsize=8)
            axes[parent, 2].legend(fontsize=8)
        fig.tight_layout()
        path = out / f"{split}-mechanism"
        fig.savefig(path.with_suffix(".png"), dpi=180)
        save_figure(
            fig,
            path,
            title=f"{split}: short-horizon acquisition versus final retained information; paired fresh interpreters",
            data=[r for r in records if r["evaluation"] == split],
            close=True,
        )
        figure_paths.append(str(path))
    with (out / "paired-contrasts.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    summary = []
    for parent in [0, 1]:
        for split in ["old_id", "old_ood", "bidirectional"]:
            for age in [32, 16384]:
                for arm in arms[1:]:
                    rr = [
                        r
                        for r in contrasts
                        if r["parent_seed"] == parent
                        and r["evaluation"] == split
                        and r["updates"] == age
                        and r["arm"] == arm
                    ]
                    summary.append(
                        {
                            "parent_seed": parent,
                            "evaluation": split,
                            "updates": age,
                            "arm": arm,
                            "paired_differences": rr,
                            "means": {
                                key: float(np.mean([r[key] for r in rr]))
                                for key in [
                                    "accuracy",
                                    "nll",
                                    "empirical_entropy_floor_nats",
                                    "excess_nll",
                                    "nll_improvement_from_initial",
                                ]
                            },
                        }
                    )
    write_json(out / "summary.json", summary)
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "bindings": bindings,
            "figures": figure_paths,
            "source_sha256": digest(__file__),
            "all_learners_complete": True,
            "all_gap_decompositions_exact": True,
            "scope": "Two independently trained parent generators. Parent0 averages its two outer seeds within each paired fresh-D seed; parent1 has one outer seed. Three D seeds are conditional replications, not three parent draws. Finite empirical entropy floor, not population entropy. Early horizon is 32 updates = 512 presentations; final is 16384 updates = 262144 presentations.",
        },
    )


if __name__ == "__main__":
    main()
