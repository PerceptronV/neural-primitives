"""Separate observed code ambiguity from residual hard-prediction error."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def ceiling(rows, codes, bag=False):
    groups = defaultdict(Counter)
    for r, code in zip(rows, codes):
        key = tuple(sorted(map(int, code))) if bag else tuple(map(int, code))
        groups[tuple(r["candidates"]), key][r["target"]] += 1
    return sum(max(c.values()) for c in groups.values()) / len(rows)


def verified_numerical_exception(out, mode, gs, ds, partition, accuracy, bound):
    """Retain, rather than round away, audited finite-precision oracle violations."""
    if accuracy <= bound + 1e-12:
        return False
    audit = read(out / "numerical-tie-audit.json")
    match = [r for r in audit["rows"] if r["consumer_seed"] == ds]
    assert mode == "pooled" and gs == 2 and partition == "old_id" and len(match) == 1
    r = match[0]
    assert abs(r["saved_accuracy"] - accuracy) < 1e-12
    assert r["saved_varying_identical_input_groups"] > 0
    assert r["unique_group_fixed_float64_accuracy"] <= bound + 1e-12
    return True


def fresh(out):
    cfg = read(out / "config.json")
    source = Path(cfg["primary_run"])
    scfg = read(source / "config.json")
    m = read(Path(scfg["dataset"]) / "manifest.json")
    new = read(source / "confirmation-bank/manifest.json")
    rows = {
        "old_id": m["splits"]["val_id"],
        "old_ood": m["splits"]["test_ood"],
        "bidirectional": read(source / "bidirectional.json"),
        "confirmation": new["rows"],
    }
    csv = []
    for mode in cfg["modes"]:
        for gs in cfg["generator_seeds"]:
            for ds in cfg["consumer_seeds"]:
                dest = out / "consumers" / f"{mode}-g{gs}-d{ds}"
                s = read(dest / "summary.json")
                for partition, rr in rows.items():
                    a = np.load(dest / f"{partition}.npz")
                    b = ceiling(rr, a["hard_codes"])
                    accuracy = float((a["hard_predicted"] == a["target"]).mean())
                    numerical_exception = verified_numerical_exception(
                        out, mode, gs, ds, partition, accuracy, b
                    )
                    assert abs(b - s["final"][partition]["collision"]["ceiling"]) < 1e-12
                    csv.append(
                        {
                            "mode": mode,
                            "generator_seed": gs,
                            "consumer_seed": ds,
                            "partition": partition,
                            "hard_accuracy": accuracy,
                            "ordered_code_ceiling": b,
                            "information_error_floor": 1 - b,
                            "residual_error": b - accuracy,
                            "audited_numerical_exception": numerical_exception,
                        }
                    )
    summary = {}
    for mode in cfg["modes"]:
        summary[mode] = {}
        for partition in rows:
            ss = [r for r in csv if r["mode"] == mode and r["partition"] == partition]
            summary[mode][partition] = {
                key: float(np.mean([r[key] for r in ss]))
                for key in (
                    "hard_accuracy",
                    "ordered_code_ceiling",
                    "information_error_floor",
                    "residual_error",
                )
            }
    plt = use_headless()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    colours = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    labels = ["Whole", "Pooled", "Shared", "Slot-specific"]
    for ax, partition in zip(axes, rows):
        for j, (mode, colour) in enumerate(zip(cfg["modes"], colours)):
            s = summary[mode][partition]
            ax.bar(
                j,
                s["information_error_floor"] * 100,
                color="#BBBBBB",
                label="Code ambiguity" if j == 0 else None,
            )
            ax.bar(
                j,
                s["residual_error"] * 100,
                bottom=s["information_error_floor"] * 100,
                color=colour,
                label="Residual error" if j == 0 else None,
            )
            for gs in range(3):
                ss = [
                    r
                    for r in csv
                    if r["mode"] == mode
                    and r["partition"] == partition
                    and r["generator_seed"] == gs
                ]
                ax.scatter(
                    j + (gs - 1) * 0.1,
                    100 * (1 - np.mean([r["hard_accuracy"] for r in ss])),
                    c="black",
                    s=12,
                    zorder=3,
                )
        ax.set_xticks(range(4), labels, fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title(partition)
        ax.set_ylabel("Hard prediction error (%)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save_figure(
        fig,
        out / "fresh-consumer-error-decomposition",
        title="Same-board ordered-code oracle ceiling; black points are3independent G means over3D initialisations",
        data=csv,
    )
    fig.savefig(out / "fresh-consumer-error-decomposition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_json(
        out / "ceiling-analysis.json",
        {
            "passed": True,
            "aggregate": summary,
            "rows": csv,
            "interpretation": "1-accuracy=(1-same-board-code-ceiling)+(ceiling-accuracy). Ceiling assumes exact deterministic evaluation. Two failed pooled-Gseed2 consumer cells exceed it by1/2 correct rows due numerical argmax variability; signed residuals and original accuracies retained, audit required. Three independent G seeds; D seeds nested.",
        },
    )


def native(roots, out):
    out.mkdir(parents=True, exist_ok=True)
    csv = []
    for root in roots:
        cfg = read(root / "config.json")
        m = read(Path(cfg["dataset"]) / "manifest.json")
        new = read(root / "confirmation-bank/manifest.json")
        rows = {
            "old_id": m["splits"]["val_id"],
            "old_ood": m["splits"]["test_ood"],
            "bidirectional": read(root / "bidirectional.json"),
            "confirmation": new["rows"],
        }
        for mode in cfg["modes"]:
            for seed in cfg["seeds"]:
                for partition, rr in rows.items():
                    a = np.load(root / "models" / f"{mode}-seed{seed}" / f"{partition}.npz")
                    ordered = ceiling(rr, a["hard_codes"])
                    bag = ceiling(rr, a["hard_codes"], True)
                    b = bag if mode in ("shared", "pooled") else ordered
                    hard = float((a["hard_predicted"] == a["target"]).mean())
                    soft = float((a["soft_predicted"] == a["target"]).mean())
                    assert hard <= b + 1e-12
                    csv.append(
                        {
                            "mode": mode,
                            "seed": seed,
                            "training_channel": "hard_forward"
                            if cfg.get("hard_forward")
                            else "relaxed",
                            "partition": partition,
                            "ordered_ceiling": ordered,
                            "bag_ceiling": bag,
                            "native_ceiling": b,
                            "hard_accuracy": hard,
                            "soft_accuracy": soft,
                            "soft_minus_hard": soft - hard,
                            "information_error_floor": 1 - b,
                            "residual_hard_error": b - hard,
                            "minimum_soft_hard_gap_from_code_ambiguity": max(soft - b, 0),
                        }
                    )
    write_json(
        out / "native-ceilings.json",
        {
            "passed": True,
            "rows": csv,
            "scope": "Empirical same-board oracle ceilings; shared/pooled use bag equivalence, others ordered codes; no task-accuracy consequence inferred from the Gumbel sampling bound.",
        },
    )
    plt = use_headless()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    keys = [
        ("whole", "relaxed"),
        ("pooled", "relaxed"),
        ("shared", "relaxed"),
        ("slot_specific", "relaxed"),
        ("pooled", "hard_forward"),
        ("shared", "hard_forward"),
    ]
    for ax, partition in zip(axes, ["old_id", "old_ood", "bidirectional", "confirmation"]):
        for j, (mode, channel) in enumerate(keys):
            ss = [
                r
                for r in csv
                if r["mode"] == mode
                and r["training_channel"] == channel
                and r["partition"] == partition
            ]
            if not ss:
                continue
            floor = np.mean([r["information_error_floor"] for r in ss]) * 100
            residual = np.mean([r["residual_hard_error"] for r in ss]) * 100
            ax.bar(j, floor, color="#BBBBBB")
            ax.bar(
                j,
                residual,
                bottom=floor,
                color="#009E73" if channel == "hard_forward" else "#0072B2",
            )
            ax.scatter(
                np.full(len(ss), j), [100 * (1 - r["hard_accuracy"]) for r in ss], c="black", s=10
            )
        ax.set_xticks(
            range(6),
            ["Whole", "Pooled", "Shared", "Slot-specific", "Pooled\nSTE", "Shared\nSTE"],
            rotation=35,
            ha="right",
            fontsize=8,
        )
        ax.set_ylim(0, 100)
        ax.set_title(partition)
        ax.set_ylabel("Hard prediction error (%)")
    fig.tight_layout()
    save_figure(
        fig,
        out / "native-error-decomposition",
        title="Grey: unavoidable code ambiguity on observed boards; colour: residual error; all3seeds shown",
        data=csv,
    )
    fig.savefig(out / "native-error-decomposition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acquisition", type=Path)
    ap.add_argument("--roots", nargs="+", type=Path)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    if a.acquisition:
        fresh(a.acquisition)
    else:
        native(a.roots, a.output)


if __name__ == "__main__":
    main()
