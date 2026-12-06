"""Read-only context breakdown for every fixed fresh-consumer cell."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.visual_nli.confirmation_report import paired_both
from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def report(out):
    cfg = read(out / "config.json")
    primary = Path(cfg["primary_run"])
    pcfg = read(primary / "config.json")
    old = read(Path(pcfg["dataset"]) / "manifest.json")
    new = read(primary / "confirmation-bank/manifest.json")
    records = []
    resident = []
    for partition, rows, images in [
        ("bidirectional", read(primary / "bidirectional.json"), old["images"]),
        ("confirmation", new["rows"], new["images"]),
    ]:
        target = np.array([r["target"] for r in rows])
        goal_ood = np.array([all(x >= 2 for x in images[r["goal"]]["category"]) for r in rows])
        board_ood = np.array(
            [any(all(x >= 2 for x in images[i]["category"]) for i in r["candidates"]) for r in rows]
        )
        masks = {
            "id_target_id_board": ~board_ood,
            "id_target_ood_board": ~goal_ood & board_ood,
            "ood_target": goal_ood,
        }
        assert np.all(sum(masks.values()) == 1)
        masks = {"all": np.ones(len(rows), bool), **masks}
        for mode in cfg["modes"]:
            root = Path(cfg["pooled_run"]) if mode == "pooled" else primary
            for gs in cfg["generator_seeds"]:
                with np.load(root / "models" / f"{mode}-seed{gs}" / f"{partition}.npz") as a:
                    assert np.array_equal(target, a["target"])
                    hit = a["hard_predicted"] == target
                for group, mask in masks.items():
                    resident.append(
                        {
                            "mode": mode,
                            "generator_seed": gs,
                            "partition": partition,
                            "group": group,
                            "accuracy": float(hit[mask].mean()),
                        }
                    )
                resident.append(
                    {
                        "mode": mode,
                        "generator_seed": gs,
                        "partition": partition,
                        "group": "both_directions",
                        "accuracy": paired_both(rows, hit),
                    }
                )
                for ds in cfg["consumer_seeds"]:
                    with np.load(
                        out / "consumers" / f"{mode}-g{gs}-d{ds}" / f"{partition}.npz"
                    ) as a:
                        assert np.array_equal(target, a["target"])
                        for condition in ["hard", "shuffle"]:
                            hit = a[condition + "_predicted"] == target
                            for group, mask in masks.items():
                                records.append(
                                    {
                                        "mode": mode,
                                        "generator_seed": gs,
                                        "consumer_seed": ds,
                                        "partition": partition,
                                        "condition": condition,
                                        "group": group,
                                        "accuracy": float(hit[mask].mean()),
                                        "records": int(mask.sum()),
                                    }
                                )
                            records.append(
                                {
                                    "mode": mode,
                                    "generator_seed": gs,
                                    "consumer_seed": ds,
                                    "partition": partition,
                                    "condition": condition,
                                    "group": "both_directions",
                                    "accuracy": paired_both(rows, hit),
                                    "records": len(rows) // 2,
                                }
                            )
    means = []
    for r in resident:
        selected = [
            x["accuracy"]
            for x in records
            if x["condition"] == "hard"
            and all(x[k] == r[k] for k in ["mode", "generator_seed", "partition", "group"])
        ]
        assert len(selected) == 3
        means.append(
            {
                **r,
                "resident_accuracy": r["accuracy"],
                "fresh_mean_accuracy": float(np.mean(selected)),
                "fresh_minus_resident": float(np.mean(selected) - r["accuracy"]),
            }
        )
    write_json(
        out / "context-breakdown.json",
        {
            "passed": True,
            "rows": records,
            "generator_means": means,
            "scope": "All36 fixed endpoints, all rows retained. Groups are evaluator-only category membership, not neural inputs. Three independent G seeds, each averaged across3D seeds. Both-directions requires both target directions correct on each shared board/view. Fresh-versus-resident differs optimisation age/regime as predeclared, not a compute-matched continuation.",
        },
    )
    plt = use_headless()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    colours = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    for ax, group, title in zip(
        axes,
        ["id_target_id_board", "id_target_ood_board", "ood_target", "both_directions"],
        [
            "ID goal / ID board",
            "ID goal / OOD-containing board",
            "OOD goal",
            "Both target directions correct",
        ],
    ):
        for j, (mode, colour) in enumerate(zip(cfg["modes"], colours)):
            ss = [
                r
                for r in means
                if r["mode"] == mode and r["partition"] == "confirmation" and r["group"] == group
            ]
            for offset, key, marker, label in [
                (-0.08, "resident_accuracy", "o", "Resident"),
                (0.08, "fresh_mean_accuracy", "^", "Fresh D (mean of3)"),
            ]:
                ax.scatter(
                    np.full(3, j + offset),
                    [r[key] * 100 for r in ss],
                    color=colour,
                    marker=marker,
                    s=25,
                    label=label if j == 0 else None,
                )
        ax.set_xticks(
            range(4),
            ["Whole", "Pooled", "Shared", "Slot-specific"],
            rotation=25,
            ha="right",
            fontsize=8,
        )
        ax.set_ylim(0, 103)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("New-bank accuracy (%)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save_figure(
        fig,
        out / "fresh-consumer-context",
        title="Independent nuisance bank; three G means shown; both directions and all failed models retained",
        data=records,
    )
    fig.savefig(out / "fresh-consumer-context.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    report(p.parse_args().output)
