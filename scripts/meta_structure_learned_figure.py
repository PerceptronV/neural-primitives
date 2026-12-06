"""Render audited lossless-recoding curves with non-negative example axes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    verification = args.run / "report/verification.json"
    assert json.loads(verification.read_text())["passed"]
    csv_file = args.run / "report/learned-bijection-acquisition.csv"
    with csv_file.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 486
    args.output.mkdir(exist_ok=False, parents=True)
    plt = use_headless()
    names = {"identity": "Original codes", "random": "Random bijection", "learned": "Meta-learnt bijection"}
    splits = {"old_id": "ID", "old_ood": "Held-out factor combinations", "bidirectional": "Bidirectional boards"}
    for metric in ["accuracy", "nll"]:
        fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.3))
        for parent in [0, 1]:
            for col, (split, title) in enumerate(splits.items()):
                ax = axes[parent, col]
                for condition, colour, style in [
                    ("identity", "#555555", "-"),
                    ("random", "#bd5b37", "--"),
                    ("learned", "#367ca5", "-"),
                ]:
                    rr = [r for r in rows if int(r["parent_seed"]) == parent
                          and r["evaluation"] == split and r["condition"] == condition]
                    ages = sorted({int(r["updates"]) for r in rr})
                    values = np.array([[next(float(r[metric]) for r in rr
                        if int(r["updates"]) == age and int(r["consumer_seed"]) == seed)
                        for age in ages] for seed in [3100, 3101, 3102]])
                    if metric == "accuracy":
                        values *= 100
                    xs = np.array(ages) * 16
                    ax.plot(xs, values.mean(0), style, color=colour, label=names[condition], linewidth=2)
                    for yy in values:
                        ax.plot(xs, yy, style, color=colour, alpha=0.22, linewidth=0.65)
                ax.axvline(512, color="black", linestyle=":", linewidth=0.8)
                ax.set_xscale("symlog", linthresh=128)
                ax.set_xlim(0, 262144)
                ax.set_xticks([0, 512, 8192, 262144], ["0", "512", "8,192", "262,144"])
                if metric == "accuracy":
                    ax.set_ylim(0, 100)
                    ax.set_ylabel("Accuracy (%)")
                else:
                    ax.set_yscale("symlog", linthresh=0.01)
                    ax.set_ylim(bottom=0)
                    ax.set_ylabel("Total NLL (nats; symlog)")
                ax.set_xlabel("Fresh-interpreter examples")
                ax.set_title(f"Parent {parent}: {title}")
                ax.grid(alpha=0.18)
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout()
        stem = args.output / f"learned-bijection-{metric}"
        fig.savefig(stem.with_suffix(".png"), dpi=180)
        save_figure(fig, stem,
            title="Fixed final lossless recoders; bold means and all three paired interpreters; dotted line marks the meta horizon",
            data=rows, close=True)
    write_json(args.output / "verification.json", {
        "passed": True, "source_sha256": digest(__file__),
        "source_csv_sha256": digest(csv_file),
        "source_verification_sha256": digest(verification),
        "scope": "Presentation-only replot of all audited metrics. Non-negative example axes fix the original plot's symlog autoscale margin; no data or scientific source changes.",
    })


if __name__ == "__main__":
    main()
