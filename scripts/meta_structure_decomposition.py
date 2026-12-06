"""Paired causal-edit decomposition: changed factor, retained context, full target."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json

KINDS = (
    "overwrite_exact",
    "overwrite_hamming",
    "symbol_lookup",
    "slot_permutation",
    "ridge_linear",
    "whole_code_lookup",
)
METRICS = ("intended", "preserved", "accuracy")
NAMES = ("Requested factor", "Other factors preserved", "Full target")


def read(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--input", type=Path, required=True)
    a = ap.parse_args()
    out = a.input
    assert read(out / "verification.json")["passed"]
    b = read(out / "behaviour.json")
    labels = ["original", *sorted(k for k in b if k != "original")]
    if set(labels) == {"original", "meta32", "meta128"}:
        labels = ["original", "meta32", "meta128"]
    rows = []
    summary = {}
    for label in labels:
        summary[label] = {}
        for kind in KINDS:
            summary[label][kind] = {}
            for condition in ("primary", "matched_control"):
                vals = []
                for seed in sorted(b[label], key=int):
                    selected = (
                        [b[label][seed][kind + "__0"]]
                        if condition == "primary"
                        else [b[label][seed][f"{kind}__{j}"] for j in range(1, 11)]
                    )
                    d = {k: float(np.mean([r[k] for r in selected])) for k in METRICS}
                    vals.append(d)
                    for metric, v in d.items():
                        rows.append(
                            {
                                "condition": label,
                                "editor": kind,
                                "consumer_seed": int(seed),
                                "intervention": condition,
                                "metric": metric,
                                "accuracy": v,
                                "null_definition": "same-mask random symbols"
                                if kind == "overwrite_exact"
                                else "target calibration context shuffle",
                            }
                        )
                summary[label][kind][condition] = {
                    k: float(np.mean([v[k] for v in vals])) for k in METRICS
                }
    plt = use_headless()
    ncols = min(4, len(labels))
    nrows = int(np.ceil(len(labels) / ncols))
    for kind, stem, title in [
        ("symbol_lookup", "local-map-decomposition", "Per-slot symbol maps"),
        ("ridge_linear", "linear-map-decomposition", "Cross-slot linear maps"),
    ]:
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.7 * nrows), squeeze=False)
        for ax, label in zip(axes.flat, labels):
            seeds = sorted(b[label], key=int)
            x = np.arange(3)
            values = {}
            for condition, offset, colour, name in [
                ("primary", -0.18, "#367ca5", "Fitted edit"),
                ("matched_control", 0.18, "#bd5b37", "Context-shuffle control"),
            ]:
                arr = (
                    np.array(
                        [
                            [
                                next(
                                    r["accuracy"]
                                    for r in rows
                                    if r["condition"] == label
                                    and r["editor"] == kind
                                    and r["consumer_seed"] == int(seed)
                                    and r["intervention"] == condition
                                    and r["metric"] == metric
                                )
                                for metric in METRICS
                            ]
                            for seed in seeds
                        ]
                    )
                    * 100
                )
                values[condition] = arr
                ax.bar(x + offset, arr.mean(0), width=0.32, color=colour, alpha=0.75, label=name)
                for i in range(len(seeds)):
                    ax.scatter(x + offset, arr[i], s=12, color="black", alpha=0.45, zorder=3)
            for i in range(len(seeds)):
                for j in range(3):
                    ax.plot(
                        [x[j] - 0.18, x[j] + 0.18],
                        [values["primary"][i, j], values["matched_control"][i, j]],
                        color="black",
                        alpha=0.25,
                        lw=0.7,
                    )
            ax.set_title(label)
            ax.set_xticks(x, NAMES, rotation=20, ha="right")
            ax.set_ylim(0, 100)
            ax.set_ylabel("Accuracy (%)")
        for ax in list(axes.flat)[len(labels) :]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"{stem}.png", dpi=180)
        save_figure(
            fig,
            out / stem,
            title=title
            + ": every dot is a fixed interpreter; lines pair its fitted edit and mean of10matched nulls",
            data=[r for r in rows if r["editor"] == kind],
            close=True,
        )
    # The full family table makes each null definition explicit; no cross-family pooled null.
    import csv

    with (out / "all-family-decomposition.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "decomposition-summary.json", summary)
    write_json(
        out / "decomposition-verification.json",
        {
            "passed": True,
            "behaviour_sha256": digest(out / "behaviour.json"),
            "input_verification_sha256": digest(out / "verification.json"),
            "source_sha256": digest(__file__),
            "families": list(KINDS),
            "no_new_neural_inference": True,
            "no_pooled_cross_family_null": True,
        },
    )


if __name__ == "__main__":
    main()
