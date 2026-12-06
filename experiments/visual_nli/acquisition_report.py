"""Verify every crossed fresh-consumer cell and plot curves against examples seen."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.visual_nli.acquisition import verify
from experiments.visual_nli.model import Interpreter
from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, seed_for, write_json


def report(out):
    torch.set_num_threads(1)
    cfg = verify(out)
    source = Path(cfg["primary_run"])
    scfg = read(source / "config.json")
    manifest = read(Path(scfg["dataset"]) / "manifest.json")
    new = read(source / "confirmation-bank/manifest.json")
    rows = {
        "old_id": manifest["splits"]["val_id"],
        "old_ood": manifest["splits"]["test_ood"],
        "bidirectional": read(source / "bidirectional.json"),
        "confirmation": new["rows"],
    }
    initial = {}
    orders = {}
    codes = {}
    csv = []
    curves = []
    aucs = []
    for mode in cfg["modes"]:
        for gs in cfg["generator_seeds"]:
            for ds in cfg["consumer_seeds"]:
                dest = out / "consumers" / f"{mode}-g{gs}-d{ds}"
                s = read(dest / "summary.json")
                assert (
                    read(dest / "status.json")["stage"] == "complete"
                    and s["updates"] == cfg["updates"]
                    and s["generator_unchanged"]
                )
                initial.setdefault(ds, s["initial_consumer_hash"])
                orders.setdefault(ds, s["order_sha256"])
                assert initial[ds] == s["initial_consumer_hash"] and orders[ds] == s["order_sha256"]
                saved = torch.load(dest / "final.pt", map_location="cpu", weights_only=False)
                assert {int(v["step"]) for v in saved["optimiser"]["state"].values()} == {
                    cfg["updates"]
                }
                d = Interpreter("whole", seed_for("visual-nli-fresh-D", ds), 4, 16)
                d.load_state_dict(saved["interpreter"])
                assert module_hash(d) == saved["interpreter_hash"] == s["final_consumer_hash"]
                assert all(torch.isfinite(v).all() for v in d.state_dict().values())
                for partition, rr in rows.items():
                    a = np.load(dest / f"{partition}.npz")
                    target = np.array([r["target"] for r in rr])
                    assert np.array_equal(target, a["target"])
                    key = (mode, gs, partition)
                    codes.setdefault(key, a["hard_codes"])
                    assert np.array_equal(codes[key], a["hard_codes"])
                    for condition in ("hard", "soft", "no_code", "shuffle"):
                        value = float((a[condition + "_predicted"] == target).mean())
                        assert value == s["final"][partition][condition]["accuracy"]
                        assert np.isclose(
                            a[condition + "_nll"].mean(), s["final"][partition][condition]["nll"]
                        )
                        csv.append(
                            {
                                "mode": mode,
                                "generator_seed": gs,
                                "consumer_seed": ds,
                                "partition": partition,
                                "condition": condition,
                                "accuracy": value,
                                "nll": float(a[condition + "_nll"].mean()),
                            }
                        )
                vv = read(dest / "validation.json")
                assert [v["updates"] for v in vv] == cfg["validation_updates"]
                for v in vv:
                    curves.append(
                        {
                            "mode": mode,
                            "generator_seed": gs,
                            "consumer_seed": ds,
                            "updates": v["updates"],
                            "examples_seen": v["examples_seen"],
                            "accuracy": v["hard"]["accuracy"],
                            "nll": v["hard"]["nll"],
                        }
                    )
                x = np.array([v["examples_seen"] for v in vv])
                y = np.array([v["hard"]["accuracy"] for v in vv])
                aucs.append(
                    {
                        "mode": mode,
                        "generator_seed": gs,
                        "consumer_seed": ds,
                        "normalised_id_auc": float(np.trapezoid(y, x) / (x[-1] - x[0])),
                    }
                )
    aggregate = {}
    for mode in cfg["modes"]:
        aggregate[mode] = {}
        for partition in rows:
            cells = np.array(
                [
                    [
                        next(
                            r["accuracy"]
                            for r in csv
                            if r["mode"] == mode
                            and r["generator_seed"] == gs
                            and r["consumer_seed"] == ds
                            and r["partition"] == partition
                            and r["condition"] == "hard"
                        )
                        for ds in cfg["consumer_seeds"]
                    ]
                    for gs in cfg["generator_seeds"]
                ]
            )
            aggregate[mode][partition] = {
                "mean": float(cells.mean()),
                "generator_means": cells.mean(1).tolist(),
                "generator_mean_sample_sd": float(cells.mean(1).std(ddof=1)),
                "crossed_3x3_cells": cells.tolist(),
            }
    paired = {}
    for partition in rows:
        a = np.array(aggregate["shared"][partition]["crossed_3x3_cells"])
        b = np.array(aggregate["pooled"][partition]["crossed_3x3_cells"])
        paired[partition] = {
            "shared_minus_pooled_mean": float((a - b).mean()),
            "by_generator_seed": (a - b).mean(1).tolist(),
            "crossed_cells": (a - b).tolist(),
        }
    plt = use_headless()
    colours = {
        "whole": "#0072B2",
        "pooled": "#E69F00",
        "shared": "#009E73",
        "slot_specific": "#CC79A7",
    }
    labels = [
        "Whole\nmessage",
        "Pooled\nembeddings",
        "Shared\npredicates",
        "Slot-specific\ndictionaries",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for ax, partition, title in zip(
        axes,
        rows,
        ["Original ID", "Original OOD", "Both target directions", "New matched-nuisance images"],
    ):
        for i, mode in enumerate(cfg["modes"]):
            a = aggregate[mode][partition]
            values = np.array(a["crossed_3x3_cells"]) * 100
            for gs in range(3):
                ax.scatter(
                    np.full(3, i) + (gs - 1) * 0.11, values[gs], c=colours[mode], s=12, alpha=0.4
                )
            ax.scatter(
                np.full(3, i),
                np.array(a["generator_means"]) * 100,
                c=colours[mode],
                marker="_",
                s=130,
            )
        ax.set_xticks(range(4), labels, fontsize=8)
        ax.set_ylim(0, 103)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Fresh-D hard accuracy (%)")
    fig.tight_layout()
    save_figure(
        fig,
        out / "fresh-consumer-final",
        title="Same fresh whole-message interpreter; 8192updates; 3G seeds × 3paired D seeds per arm",
        data=csv,
    )
    fig.savefig(out / "fresh-consumer-final.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ages = cfg["validation_updates"]
    x = np.array(ages) * cfg["batch_size"]
    for mode in cfg["modes"]:
        values = np.array(
            [
                [
                    [
                        next(
                            r["accuracy"]
                            for r in curves
                            if r["mode"] == mode
                            and r["generator_seed"] == gs
                            and r["consumer_seed"] == ds
                            and r["updates"] == age
                        )
                        for age in ages
                    ]
                    for ds in cfg["consumer_seeds"]
                ]
                for gs in cfg["generator_seeds"]
            ]
        )
        gm = values.mean(1)
        for y in gm:
            ax.plot(x, y * 100, color=colours[mode], alpha=0.3, lw=0.7)
        ax.plot(x, gm.mean(0) * 100, color=colours[mode], label=mode, lw=2)
        ax.fill_between(
            x,
            (gm.mean(0) - gm.std(0, ddof=1)) * 100,
            (gm.mean(0) + gm.std(0, ddof=1)) * 100,
            color=colours[mode],
            alpha=0.09,
        )
    ax.set_xlabel("Training examples seen (repeated draws included)")
    ax.set_ylabel("ID hard accuracy (%)")
    ax.set_ylim(0, 103)
    ax.legend()
    fig.tight_layout()
    save_figure(
        fig,
        out / "fresh-consumer-curves",
        title="Fresh consumer acquisition; lines average D seeds, ribbons vary G seeds (n=3)",
        data=curves,
    )
    fig.savefig(out / "fresh-consumer-curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_json(
        out / "summary.json",
        {
            "aggregate": aggregate,
            "shared_minus_pooled": paired,
            "id_auc_cells": aucs,
            "consumers": 36,
            "all_fixed8192_endpoints": True,
            "paired_initial_consumer_and_sampling_by_D_seed": True,
            "G_frozen_and_hard_codes_identical_across_D_seeds": True,
            "inherited_interpreter_state": False,
            "uncertainty": "Crossed3G×3D design; show individual cells and3G means, not9independent language seeds",
        },
    )
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "complete_consumers": 36,
            "adam_steps": 8192,
            "prediction_arrays_checked": True,
            "teacher_unchanged": True,
            "fresh_initialisation_and_order_pairing_checked": True,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    report(a.output)


if __name__ == "__main__":
    main()
