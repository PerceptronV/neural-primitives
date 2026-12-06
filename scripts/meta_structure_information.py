"""Decompose information changes into message entropy and conditional view variability."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json
from scripts.meta_structure_frozen import distributions
from scripts.run_shape_teachability import check_binding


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
    rows, bindings = [], []
    for parent, campaign in enumerate([a.parent0, a.parent1]):
        acq = campaign / "acquisition"
        prepared = check_binding(acq)
        config = read(acq / "config.json")
        manifest = read(Path(config["dataset"]) / "manifest.json")
        info = {}
        for label in config["conditions"]:
            info[label], _, _ = distributions(manifest, np.load(acq / f"{label}-codes.npy"))
        for label, values in info.items():
            row = {
                "parent_seed": parent,
                "condition": label,
                "arm": label.rsplit("_", 1)[0] if label != "original" else "original",
                "outer_seed": int(label.rsplit("_", 1)[1]) if label != "original" else -1,
            }
            for key in [
                "category_information_bits",
                "code_entropy_bits",
                "view_variability_bits",
                "observed_codes",
                "category_decoding_ceiling",
            ]:
                row[key] = values[key]
                row["delta_" + key] = values[key] - info["original"][key]
            for f in values["factors"]:
                row[f"factor{f['factor']}_conditional_information_bits"] = f[
                    "conditional_information_bits"
                ]
            assert (
                abs(
                    row["delta_category_information_bits"]
                    - row["delta_code_entropy_bits"]
                    + row["delta_view_variability_bits"]
                )
                < 1e-12
            )
            rows.append(row)
        bindings.append(
            {
                "parent_seed": parent,
                "prepared_sha256": digest(acq / "prepared.json"),
                "generator_hashes": {
                    k: v["producer_hash"] for k, v in prepared["conditions"].items()
                },
            }
        )
    plt = use_headless()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    keys = [
        "delta_category_information_bits",
        "delta_code_entropy_bits",
        "delta_view_variability_bits",
    ]
    names = ["Category information: ΔI(C;Z)", "Message entropy: ΔH(Z)", "View variability: ΔH(Z|C)"]
    arms = ["meta", "anchored_meta", "anchor"]
    for ax, key, title in zip(axes, keys, names):
        for parent, colour, marker, offset in [
            (0, "#367ca5", "o", -0.13),
            (1, "#bd5b37", "s", 0.13),
        ]:
            for i, arm in enumerate(arms):
                rr = [r for r in rows if r["parent_seed"] == parent and r["arm"] == arm]
                ys = [r[key] for r in rr]
                xx = (
                    i + offset + np.linspace(-0.035, 0.035, len(ys))
                    if len(ys) > 1
                    else [i + offset]
                )
                ax.scatter(
                    xx,
                    ys,
                    color=colour,
                    marker=marker,
                    label=f"Parent seed {parent}" if i == 0 else None,
                    s=40,
                )
        ax.axhline(0, color="grey", linewidth=0.7)
        ax.set_xticks(range(3), ["Meta", "Meta + anchor", "Anchor"])
        ax.set_ylabel("Change from own parent (bits)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "information-loss-decomposition.png", dpi=180)
    save_figure(
        fig,
        out / "information-loss-decomposition",
        title="Exact finite identity ΔI(C;Z)=ΔH(Z)−ΔH(Z|C); all outer runs, two independently trained parents",
        data=rows,
        close=True,
    )
    write_json(out / "summary.json", rows)
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "identity_tolerance_bits": 1e-12,
            "bindings": bindings,
            "source_sha256": digest(__file__),
            "distribution_helper_sha256": digest(
                Path(__file__).parent / "meta_structure_frozen.py"
            ),
            "scope": "Uniform64categories and8held-out goal views/category from the already-exposed development image bank. Factor labels used only in analysis. Conditional view variability means hard-code variability across category views, not stochastic channel noise. Whole-code counts are not alphabet vocabulary size. Two parent draws, outer seeds2/1; no population significance test.",
        },
    )


if __name__ == "__main__":
    main()
