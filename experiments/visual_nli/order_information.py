"""Audit extra slot-order information available to the common fresh interpreter."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.visual_nli.ceilings import ceiling, verified_numerical_exception
from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def run(out: Path):
    cfg = read(out / "config.json")
    source = Path(cfg["primary_run"])
    scfg = read(source / "config.json")
    manifest = read(Path(scfg["dataset"]) / "manifest.json")
    rows = {
        "old_id": manifest["splits"]["val_id"],
        "old_ood": manifest["splits"]["test_ood"],
        "bidirectional": read(source / "bidirectional.json"),
        "confirmation": read(source / "confirmation-bank/manifest.json")["rows"],
    }
    records = []
    for mode in cfg["modes"]:
        for gs in cfg["generator_seeds"]:
            for ds in cfg["consumer_seeds"]:
                dest = out / "consumers" / f"{mode}-g{gs}-d{ds}"
                for partition, rr in rows.items():
                    with np.load(dest / f"{partition}.npz") as a:
                        ordered = ceiling(rr, a["hard_codes"])
                        bag = ceiling(rr, a["hard_codes"], True)
                        acc = float((a["hard_predicted"] == a["target"]).mean())
                    assert bag <= ordered + 1e-12
                    numerical_exception = verified_numerical_exception(
                        out, mode, gs, ds, partition, acc, ordered
                    )
                    native = bag if mode in ("shared", "pooled") else ordered
                    records.append(
                        {
                            "mode": mode,
                            "generator_seed": gs,
                            "consumer_seed": ds,
                            "partition": partition,
                            "hard_accuracy": acc,
                            "ordered_ceiling": ordered,
                            "bag_ceiling": bag,
                            "native_ceiling": native,
                            "order_ceiling_advantage": ordered - bag,
                            "exceeds_native_ceiling": bool(acc > native + 1e-12),
                            "audited_numerical_exception": numerical_exception,
                            "excess_requires_order": bool(acc > bag + 1e-12 and not numerical_exception),
                            "minimum_accuracy_gain_requiring_order": 0.0 if numerical_exception else max(acc - bag, 0.0),
                        }
                    )
    fig, axes = use_headless().subplots(1, 4, figsize=(13, 3.7))
    for ax, partition in zip(axes, rows):
        for j, mode in enumerate(cfg["modes"]):
            ss = [r for r in records if r["mode"] == mode and r["partition"] == partition]
            for offset, field, colour, marker in [
                (-0.22, "bag_ceiling", "#999999", "_"),
                (0, "ordered_ceiling", "#0072B2", "_"),
                (0.22, "hard_accuracy", "#D55E00", "o"),
            ]:
                yy = [
                    100 * np.mean([r[field] for r in ss if r["generator_seed"] == gs])
                    for gs in cfg["generator_seeds"]
                ]
                ax.scatter(
                    np.array([j] * len(yy)) + offset,
                    yy,
                    color=colour,
                    marker=marker,
                    s=35,
                    label=field.replace("_", " ") if j == 0 else None,
                )
        ax.set_xticks(range(len(cfg["modes"])), cfg["modes"], rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 102)
        ax.set_title(partition)
        ax.set_ylabel("Accuracy / oracle ceiling (%)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save_figure(
        fig,
        out / "fresh-consumer-order-information",
        title="Fresh whole-message D sees order; each point is one G seed, averaged across three fresh D seeds",
        data=records,
    )
    fig.savefig(out / "fresh-consumer-order-information.png", dpi=180, bbox_inches="tight")
    write_json(
        out / "order-information.json",
        {
            "passed": True,
            "rows": records,
            "scope": "Ordered and bag same-board empirical oracle ceilings. Fresh whole-message D may exploit slot-order distinctions invisible to native shared/pooled D. Exceeding the bag ceiling implies reliance on order only under exact deterministic execution; two explicitly audited near-chance floating-point exceptions are excluded from that inference but retained in all metrics; remaining below it does not prove order is unused. Three independent G seeds; D seeds nested within G.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args().output)
