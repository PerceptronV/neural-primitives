"""Independent-parent geometry controls, with paired interaction contrasts and array audits."""

import argparse
import csv
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json
from scripts.run_shape_teachability import check_binding


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--parent0", type=Path, required=True)
    ap.add_argument("--parent1", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    out = a.output
    out.mkdir(exist_ok=False, parents=True)
    (out / "reporter.py.txt").write_bytes(Path(__file__).read_bytes())
    inputs = [a.parent0, a.parent1]
    try:
        while not all((p / "verification.json").exists() for p in inputs):
            if not a.wait:
                raise RuntimeError("Both control reports must be complete")
            for p in inputs:
                state = read(p / "status.json")
                if state["stage"] == "failed":
                    raise RuntimeError(f"Failed control: {p}: {state}")
            write_json(out / "status.json", {"stage": "waiting_both_controls", "pid": os.getpid()})
            time.sleep(20)
        assert (inputs[0] / "permutation.json").read_bytes() == (
            inputs[1] / "permutation.json"
        ).read_bytes()
        rows, bindings = [], []
        for parent, source in enumerate(inputs):
            assert read(source / "verification.json")["passed"]
            check_binding(source)
            cfg = read(source / "config.json")
            base = Path(cfg["unscrambled_source"])
            check_binding(base)
            table = list(csv.DictReader((source / "bijection-acquisition.csv").open()))
            bindings.append(
                {
                    "parent_seed": parent,
                    "prepared_sha256": digest(source / "prepared.json"),
                    "verification_sha256": digest(source / "verification.json"),
                    "csv_sha256": digest(source / "bijection-acquisition.csv"),
                }
            )
            for r in table:
                r["parent_seed"] = parent
                for key in ["updates", "examples_seen", "consumer_seed"]:
                    r[key] = int(r[key])
                for key in ["accuracy", "nll"]:
                    r[key] = float(r[key])
                folder = (
                    source / "learners" / f"{r['base_condition']}_scrambled-{r['consumer_seed']}"
                    if r["interface"] == "scrambled"
                    else base / "learners" / f"{r['base_condition']}-{r['consumer_seed']}"
                )
                assert read(folder / "status.json")["stage"] == "complete"
                saved = np.load(folder / f"predictions-{r['updates']}.npz")
                split = r["evaluation"]
                assert (
                    float((saved[split + "_predicted"] == saved[split + "_target"]).mean())
                    == r["accuracy"]
                )
                assert abs(float(saved[split + "_nll"].mean()) - r["nll"]) < 1e-10
                rows.append(r)
        contrasts = []
        for parent in [0, 1]:
            for split in ["old_id", "old_ood", "bidirectional"]:
                for age in [32, 128, 16384]:
                    for seed in [3100, 3101, 3102]:
                        subset = [
                            r
                            for r in rows
                            if r["parent_seed"] == parent
                            and r["evaluation"] == split
                            and r["updates"] == age
                            and r["consumer_seed"] == seed
                        ]
                        assert len(subset) == 4
                        for metric in ["accuracy", "nll"]:
                            vals = {
                                (r["base_condition"], r["interface"]): r[metric] for r in subset
                            }
                            original_advantage = (
                                vals["meta_0", "original"] - vals["original", "original"]
                            )
                            scrambled_advantage = (
                                vals["meta_0", "scrambled"] - vals["original", "scrambled"]
                            )
                            contrasts.append(
                                {
                                    "parent_seed": parent,
                                    "evaluation": split,
                                    "updates": age,
                                    "consumer_seed": seed,
                                    "metric": metric,
                                    "meta_minus_parent_original": original_advantage,
                                    "meta_minus_parent_scrambled": scrambled_advantage,
                                    "interaction_original_minus_scrambled": original_advantage
                                    - scrambled_advantage,
                                    "parent_scramble_effect": vals["original", "scrambled"]
                                    - vals["original", "original"],
                                    "meta_scramble_effect": vals["meta_0", "scrambled"]
                                    - vals["meta_0", "original"],
                                }
                            )
        plt = use_headless()
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
        for parent in [0, 1]:
            for col, split in enumerate(["old_id", "old_ood", "bidirectional"]):
                ax = axes[parent, col]
                for condition, colour in [("original", "#555555"), ("meta_0", "#bd5b37")]:
                    for interface, style in [("original", "-"), ("scrambled", "--")]:
                        selected = [
                            r
                            for r in rows
                            if r["parent_seed"] == parent
                            and r["evaluation"] == split
                            and r["base_condition"] == condition
                            and r["interface"] == interface
                        ]
                        ages = sorted({r["updates"] for r in selected})
                        y = (
                            np.array(
                                [
                                    [
                                        next(
                                            r["accuracy"]
                                            for r in selected
                                            if r["updates"] == age and r["consumer_seed"] == seed
                                        )
                                        for age in ages
                                    ]
                                    for seed in [3100, 3101, 3102]
                                ]
                            )
                            * 100
                        )
                        x = np.array(ages) * 16
                        ax.plot(
                            x,
                            y.mean(0),
                            style,
                            color=colour,
                            label=f"{'Parent' if condition == 'original' else 'Meta'}: {'unchanged' if interface == 'original' else 'recoded'}",
                        )
                        ax.fill_between(
                            x,
                            y.mean(0) - y.std(0, ddof=1),
                            y.mean(0) + y.std(0, ddof=1),
                            color=colour,
                            alpha=0.07,
                        )
                ax.set_xscale("symlog", linthresh=128)
                ax.axvline(512, color="black", linewidth=0.7, linestyle=":")
                ax.set_title(f"Parent seed {parent}: {split}")
                ax.set_ylabel("Accuracy (%)")
                ax.set_xlabel("Fresh-interpreter examples seen")
                ax.set_ylim(0, 100)
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "two-parent-geometry.png", dpi=180)
        save_figure(
            fig,
            out / "two-parent-geometry",
            title="Exact information-preserving relabelling: two independent parents, one fixed permutation, three paired fresh interpreters",
            data=rows,
            close=True,
        )
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for col, split in enumerate(["old_id", "old_ood", "bidirectional"]):
            ax = axes[col]
            for parent, colour in [(0, "#367ca5"), (1, "#bd5b37")]:
                selected = [
                    r
                    for r in contrasts
                    if r["parent_seed"] == parent
                    and r["evaluation"] == split
                    and r["updates"] == 32
                    and r["metric"] == "accuracy"
                ]
                for i, key in enumerate(
                    ["meta_minus_parent_original", "meta_minus_parent_scrambled"]
                ):
                    ys = np.array([r[key] for r in selected]) * 100
                    x = i + (-0.12 if parent == 0 else 0.12)
                    ax.scatter(
                        [x] * 3, ys, color=colour, label=f"Parent seed {parent}" if i == 0 else None
                    )
                    ax.plot([x - 0.05, x + 0.05], [ys.mean()] * 2, color=colour, linewidth=2)
                for r in selected:
                    off = -0.12 if parent == 0 else 0.12
                    ax.plot(
                        [off, 1 + off],
                        [
                            r["meta_minus_parent_original"] * 100,
                            r["meta_minus_parent_scrambled"] * 100,
                        ],
                        color=colour,
                        alpha=0.25,
                        linewidth=0.7,
                    )
            ax.axhline(0, color="grey", linewidth=0.7)
            ax.set_xticks([0, 1], ["Unchanged codes", "Same bijective recoding"])
            ax.set_ylabel("Meta advantage at32 updates (pp)")
            ax.set_title(split)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "paired-early-geometry.png", dpi=180)
        save_figure(
            fig,
            out / "paired-early-geometry",
            title="Does information-preserving recoding change the early meta advantage? All paired interpreter seeds, fixed32-update horizon",
            data=contrasts,
            close=True,
        )
        write_json(out / "contrasts.json", contrasts)
        write_json(
            out / "verification.json",
            {
                "passed": True,
                "all_NLL_and_accuracy_arrays_reconstructed": True,
                "same_fixed_permutation_bytes_across_parents": True,
                "bindings": bindings,
                "source_sha256": digest(__file__),
                "scope": "All three D seeds shown; two independent original parents but only one fixed permutation. No randomisation-population inference. Positive accuracy interaction means the meta advantage is larger before recoding; descriptive paired contrast.",
            },
        )
        write_json(out / "status.json", {"stage": "complete", "pid": os.getpid()})
    except BaseException as error:
        write_json(
            out / "status.json",
            {
                "stage": "failed",
                "pid": os.getpid(),
                "error": repr(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
