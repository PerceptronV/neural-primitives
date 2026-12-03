"""All-seed confirmation figures and independent prediction-ledger checks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from experiments.visual_nli.run import read, verify_binding
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def paired_both(rows, correct):
    boards = defaultdict(lambda: defaultdict(list))
    for r, hit in zip(rows, correct):
        boards[tuple(r["candidates"])][r["target"]].append(bool(hit))
    values = []
    for targets in boards.values():
        assert len(targets) == 2 and {len(x) for x in targets.values()} == {8}
        a, b = targets.values()
        values.extend(np.logical_and(a, b))
    return float(np.mean(values))


def report(root):
    cfg, _ = verify_binding(root)
    bankdir = root / "confirmation-bank"
    new = read(bankdir / "manifest.json")
    complete = read(bankdir / "complete.json")
    assert digest(bankdir / "manifest.json") == complete["manifest_sha256"]
    old = read(Path(cfg["dataset"]) / "manifest.json")
    rows = {
        "old_id": old["splits"]["val_id"],
        "old_ood": old["splits"]["test_ood"],
        "bidirectional": read(root / "bidirectional.json"),
        "confirmation": new["rows"],
    }
    csv = []
    details = {}
    for seed in cfg["seeds"]:
        for mode in cfg["modes"]:
            dest = root / "models" / f"{mode}-seed{seed}"
            details[f"{mode}-seed{seed}"] = {}
            for partition, rr in rows.items():
                arrays = np.load(dest / f"{partition}.npz")
                metrics = read(dest / f"{partition}.json")
                target = np.array([r["target"] for r in rr])
                assert np.array_equal(target, arrays["target"])
                images = new["images"] if partition == "confirmation" else old["images"]
                target_ood = np.array(
                    [all(x >= 2 for x in images[r["goal"]]["category"]) for r in rr]
                )
                board_ood = np.array(
                    [
                        any(all(x >= 2 for x in images[i]["category"]) for i in r["candidates"])
                        for r in rr
                    ]
                )
                subgroups = {
                    "all": np.ones(len(rr), bool),
                    "id_target_id_board": ~board_ood,
                    "id_target_ood_board": ~target_ood & board_ood,
                    "ood_target": target_ood,
                }
                detail = {}
                for condition in ["hard", "soft", "no_code", "shuffle"]:
                    hit = arrays[condition + "_predicted"] == target
                    assert float(hit.mean()) == metrics[condition]["accuracy"]
                    assert np.isclose(arrays[condition + "_nll"].mean(), metrics[condition]["nll"])
                    detail[condition] = {}
                    for group, mask in subgroups.items():
                        if not mask.any():
                            continue
                        accuracy = float(hit[mask].mean())
                        detail[condition][group] = {
                            "accuracy": accuracy,
                            "records": int(mask.sum()),
                        }
                        csv.append(
                            {
                                "mode": mode,
                                "seed": seed,
                                "partition": partition,
                                "condition": condition,
                                "group": group,
                                "accuracy": accuracy,
                                "records": int(mask.sum()),
                            }
                        )
                    if partition in ("bidirectional", "confirmation"):
                        joint = paired_both(rr, hit)
                        detail[condition]["both_directions"] = joint
                        csv.append(
                            {
                                "mode": mode,
                                "seed": seed,
                                "partition": partition,
                                "condition": condition,
                                "group": "both_directions",
                                "accuracy": joint,
                                "records": len(rr) // 2,
                            }
                        )
                q = arrays["soft_codes"]
                assert np.isfinite(q).all() and np.allclose(q.sum(-1), 1, atol=1e-6)
                assert np.array_equal(arrays["hard_codes"], q.argmax(-1))
                # Equal weighting of goal images, not repeated board appearances.
                _, unique = np.unique([r["goal"] for r in rr], return_index=True)
                uniqueq = q[unique]
                detail["generator"] = {
                    "mean_max_probability": float(uniqueq.max(-1).mean()),
                    "mean_entropy_nats": float(
                        -(uniqueq * np.log(np.clip(uniqueq, 1e-30, None))).sum(-1).mean()
                    ),
                    "unique_ordered_codes": len(np.unique(arrays["hard_codes"][unique], axis=0)),
                    "unique_bags": len(
                        np.unique(np.sort(arrays["hard_codes"][unique], axis=1), axis=0)
                    ),
                }
                details[f"{mode}-seed{seed}"][partition] = detail
    aggregate = {}
    for mode in cfg["modes"]:
        aggregate[mode] = {}
        for partition in rows:
            aggregate[mode][partition] = {}
            for condition in ("hard", "soft", "no_code", "shuffle"):
                aggregate[mode][partition][condition] = {}
                for group in sorted({r["group"] for r in csv if r["partition"] == partition}):
                    values = [
                        r["accuracy"]
                        for r in csv
                        if r["mode"] == mode
                        and r["partition"] == partition
                        and r["condition"] == condition
                        and r["group"] == group
                    ]
                    if values:
                        assert len(values) == 3
                        aggregate[mode][partition][condition][group] = {
                            "mean": float(np.mean(values)),
                            "sample_sd": float(np.std(values, ddof=1)),
                            "seeds": values,
                        }
    write_json(
        root / "confirmation-audit.json",
        {
            "passed": True,
            "models": len(cfg["modes"]) * len(cfg["seeds"]),
            "target_prediction_nll_checks": True,
            "hard_argmax_soft_code_checks": True,
            "bank_manifest_sha256": complete["manifest_sha256"],
            "all_bidirectional_boards_have_two_targets_eight_views": True,
            "details": details,
            "aggregate": aggregate,
        },
    )
    plt = use_headless()
    colours = ["#0072B2", "#009E73", "#D55E00"]
    labels = [
        {
            "whole": "Whole\nmessage",
            "shared": "Shared\npredicates",
            "slot_specific": "Slot-specific\ndictionaries",
            "pooled": "Pooled\nembeddings",
        }[m]
        for m in cfg["modes"]
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, partition, title in zip(
        axes,
        rows,
        ["Original ID", "Original OOD", "Both target directions", "New matched-nuisance images"],
    ):
        for j, (mode, colour) in enumerate(zip(cfg["modes"], colours)):
            for offset, condition, marker in [(-0.07, "hard", "o"), (0.07, "soft", "x")]:
                s = aggregate[mode][partition][condition]["all"]
                y = np.array(s["seeds"]) * 100
                ax.scatter(
                    np.full(3, j + offset),
                    y,
                    color=colour,
                    marker=marker,
                    s=25,
                    label=condition if j == 0 else None,
                )
                if condition == "hard":
                    ax.errorbar(
                        j - 0.07,
                        s["mean"] * 100,
                        s["sample_sd"] * 100,
                        color=colour,
                        capsize=4,
                        fmt="_",
                    )
        ax.set_xticks(range(len(cfg["modes"])), labels, fontsize=8)
        ax.set_ylim(0, 103)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Accuracy (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        root / "confirmation-accuracy",
        title="Fixed final models: hard primary (circles), soft secondary (crosses); three independent seeds",
        data=csv,
    )
    fig.savefig(root / "confirmation-accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, group, title in zip(
        axes,
        ["id_target_id_board", "id_target_ood_board", "ood_target"],
        ["ID goal / ID board", "ID goal / OOD-containing board", "OOD goal"],
    ):
        for j, (mode, colour) in enumerate(zip(cfg["modes"], colours)):
            for off, partition, marker in [
                (-0.07, "bidirectional", "o"),
                (0.07, "confirmation", "^"),
            ]:
                s = aggregate[mode][partition]["hard"][group]
                ax.scatter(
                    np.full(3, j + off),
                    np.array(s["seeds"]) * 100,
                    c=colour,
                    marker=marker,
                    label=partition if j == 0 else None,
                )
        ax.set_xticks(range(len(cfg["modes"])), labels, fontsize=8)
        ax.set_ylim(0, 103)
        ax.set_title(title)
        ax.set_ylabel("Hard programme accuracy (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        root / "directional-accuracy",
        title="Full disambiguation reveals both directions; all seeds retained",
        data=csv,
    )
    fig.savefig(root / "directional-accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    report(a.output)


if __name__ == "__main__":
    main()
