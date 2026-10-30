"""Descriptive colour/footprint rules for the frozen grid3 learned-code atlas."""

import argparse
import csv
import json
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json
from scripts.analyse_selection_disentanglement import association, symbol_palette


def read(path):
    return json.loads(Path(path).read_text())


def csv_write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--atlas", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    verification = read(args.atlas / "verification.json")
    summary = read(args.atlas / "summary.json")
    assert (
        verification["passed"]
        and digest(args.atlas / "summary.json") == verification["summary_sha256"]
    )
    request = read(args.atlas / "request.json")
    complete = read(args.dataset / "complete.json")
    assert digest(args.dataset / "complete.json") == request["dataset_complete_sha256"]
    assert digest(args.dataset / "images.npy") == complete["images_sha256"]
    assert digest(args.dataset / "manifest.json") == complete["manifest_sha256"]
    m = read(args.dataset / "manifest.json")
    views = read(args.atlas / "all-view-codes.json")
    categories = {r["label"]: r for r in summary["categories"]}
    z = np.array([[r[f"slot_{j}"] for j in range(1, 17)] for r in views])
    f = np.array([categories[r["category"]]["factors"] for r in views])
    assert z.shape == (216, 16) and f.shape == (216, 3)
    index = {r["id"]: i for i, r in enumerate(m["images"])}
    bank = np.load(args.dataset / "images.npy", mmap_mode="r")
    all_areas = {
        threshold: np.array(
            [
                int((np.ptp(bank[index[r["image_id"]]].astype(np.int16), axis=2) > threshold).sum())
                for r in views
            ]
        )
        for threshold in [10, 20, 30]
    }
    area = all_areas[20]
    red = f[:, 0] == 0
    assert (area > 0).all()
    slot_metrics = []
    for j in range(16):
        values, counts = np.unique(z[:, j], return_counts=True)
        p = counts / len(z)
        row = {
            "slot": j + 1,
            "symbols_used": len(values),
            "symbols": " ".join(map(str, values)),
            "entropy_bits": float(-(p * np.log2(p)).sum()),
        }
        for k, name in enumerate(["colour", "size", "shape"]):
            row[name + "_entropy_fraction"] = association(z[:, j], f[:, k])[
                "fraction_factor_entropy"
            ]
        slot_metrics.append(row)
    cutoff7 = float((area[z[:, 6] == 6].max() + area[z[:, 6] != 6].min()) / 2)
    cutoff12 = float((area[z[:, 11] == 2].max() + area[z[:, 11] != 2].min()) / 2)
    predicted_rules = {
        "slot3_red_flag": np.where(red, 7, 1),
        "slot7_footprint_and_red": np.where(area < cutoff7, 6, np.where(red, 3, 1)),
        "slot12_footprint_and_red": np.where(area < cutoff12, 2, np.where(red, 1, 4)),
        "slot6_colour_size_shape": np.where(red & (f[:, 1] >= 1) & (f[:, 2] != 1), 2, 0),
        "slot14_nonred_large_sphere": np.where((f[:, 1] == 2) & (f[:, 2] == 0), 2, 1),
    }
    rule_slots = {
        "slot3_red_flag": 2,
        "slot7_footprint_and_red": 6,
        "slot12_footprint_and_red": 11,
        "slot6_colour_size_shape": 5,
        "slot14_nonred_large_sphere": 13,
    }
    rules = {}
    for name, pred in predicted_rules.items():
        keep = ~red if name == "slot14_nonred_large_sphere" else np.ones(len(z), dtype=bool)
        rules[name] = {
            "correct": int((pred[keep] == z[keep, rule_slots[name]]).sum()),
            "views": int(keep.sum()),
        }
        assert rules[name]["correct"] == rules[name]["views"]
    pairs = []
    modal = {tuple(c["factors"]): np.array(c["modal_code"]) for c in summary["categories"]}
    for left, right in combinations(range(3), 2):
        distances = [
            int(np.count_nonzero(modal[left, size, shape] != modal[right, size, shape]))
            for size in range(3)
            for shape in range(3)
        ]
        pairs.append(
            {
                "left": m["ontology"]["colour"][left],
                "right": m["ontology"]["colour"][right],
                "pairs": 9,
                "mean_changed_slots": float(np.mean(distances)),
                "counts": distances,
            }
        )
    baselines = {}
    for mode in [
        "red_flag",
        "colour",
        "colour_size",
        "colour_shape",
        "red_flag_area",
        "colour_area",
    ]:
        predicted = []
        for i in range(len(z)):
            keep = np.any(f != f[i], axis=1)
            keep &= red == red[i] if mode.startswith("red_flag") else f[:, 0] == f[i, 0]
            if mode == "colour_size":
                keep &= f[:, 1] == f[i, 1]
            if mode == "colour_shape":
                keep &= f[:, 2] == f[i, 2]
            ids = np.flatnonzero(keep)
            assert len(ids) > 0 and not np.any(np.all(f[ids] == f[i], axis=1))
            if mode.endswith("area"):
                ids = ids[np.argsort(abs(np.log(area[ids]) - np.log(area[i])), kind="stable")[:5]]
            predicted.append([np.bincount(z[ids, j], minlength=8).argmax() for j in range(16)])
        predicted = np.array(predicted)
        baselines[mode] = {
            "individual_symbol_accuracy": float((predicted == z).mean()),
            "whole_message_accuracy": float(np.all(predicted == z, axis=1).mean()),
            "scope": "Posthoc leave-entire-category-out surrogate; no neural model fitting or independent-test claim",
        }
        np.savez_compressed(
            out / f"surrogate-{mode}.npz", predicted=predicted, observed=z, factors=f
        )
    sensitivity = {}
    for threshold, a in all_areas.items():
        sensitivity[threshold] = {
            "slot7_low_max": int(a[z[:, 6] == 6].max()),
            "slot7_high_min": int(a[z[:, 6] != 6].min()),
            "slot12_low_max": int(a[z[:, 11] == 2].max()),
            "slot12_high_min": int(a[z[:, 11] != 2].min()),
        }
    category_rows = []
    for label, c in categories.items():
        keep = np.all(f == c["factors"], axis=1)
        assert keep.sum() == 8
        category_rows.append(
            {
                "category": label,
                "colour": m["ontology"]["colour"][c["factors"][0]],
                "size": m["ontology"]["size"][c["factors"][1]],
                "shape": m["ontology"]["shape"][c["factors"][2]],
                "ood": c["ood"],
                "area_mean": float(area[keep].mean()),
                "area_min": int(area[keep].min()),
                "area_max": int(area[keep].max()),
                "modal_code": " ".join(map(str, c["modal_code"])),
            }
        )
    view_rows = [{**r, "foreground_pixels": int(a)} for r, a in zip(views, area)]
    csv_write(out / "views-and-footprint.csv", view_rows)
    csv_write(out / "categories-and-footprint.csv", category_rows)
    csv_write(out / "slot-metrics.csv", slot_metrics)
    result = {
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "goal_views": 216,
        "categories": 27,
        "mask_definition": "max(R,G,B)-min(R,G,B)>20 on stored128x128 RGB; count coloured pixels",
        "cutoff7_pixels": cutoff7,
        "cutoff12_pixels": cutoff12,
        "rules": rules,
        "colour_modal_distances": pairs,
        "near_duplicate_slots": {
            "slots5_and11_equal": int((z[:, 4] == z[:, 10]).sum()),
            "slot13_matches_4_if_slot5_is4_else5": int(
                (z[:, 12] == np.where(z[:, 4] == 4, 4, 5)).sum()
            ),
            "views": 216,
        },
        "slot_metrics": slot_metrics,
        "surrogates": baselines,
        "mask_threshold_sensitivity": sensitivity,
        "interpretation": "Strong red/not-red split plus apparent-footprint thresholds, distributed refinements and near-repeated information. Descriptive correlations, not causal encoder attribution or factor disentanglement.",
        "limits": "Thresholds selected posthoc from these216 images. Surrogates exclude entire categories but reuse this exploratory atlas; token accuracy is inflated by repeated slots and is not whole-code or task accuracy.",
        "weights_updated": False,
        "new_model_inference": False,
        "test_id_evaluated": False,
    }
    write_json(out / "summary.json", result)
    plt = use_headless()
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(3, 1, figsize=(12, 12), layout="constrained")
    for colour, ax in zip(m["ontology"]["colour"], axes):
        rows = sorted(
            [r for r in category_rows if r["colour"] == colour], key=lambda r: r["area_mean"]
        )
        matrix = np.array([[int(x) for x in r["modal_code"].split()] for r in rows])
        ax.imshow(
            matrix, cmap=ListedColormap(symbol_palette(8)), vmin=-0.5, vmax=7.5, aspect="auto"
        )
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, str(v), ha="center", va="center", color="white", fontsize=9)
        ax.set_yticks(
            range(9),
            [f"{r['size']} {r['shape']} · {r['area_mean']:.0f} px" for r in rows],
            fontsize=9,
        )
        ax.set_xticks(range(16), range(1, 17))
        ax.xaxis.tick_top()
        ax.grid(False)
        ax.set_title(f"{colour.capitalize()}: increasing visible footprint", pad=24)
        for slot in [2, 6, 11]:
            ax.add_patch(
                Rectangle(
                    (slot - 0.49, -0.49), 0.98, 8.98, fill=False, edgecolor="black", linewidth=2
                )
            )
        for cutoff in [cutoff7, cutoff12]:
            edge = sum(r["area_mean"] < cutoff for r in rows) - 0.5
            ax.axhline(edge, color="white", linewidth=3)
    save_figure(
        fig,
        out / "footprint-pattern.pdf",
        title="Same frozen messages, sorted by coloured-pixel area; outlined slots3/7/12",
        data=category_rows,
    )
    fig.savefig(out / "footprint-pattern.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    shutil.copyfile(__file__, out / "analysis_source.py")
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "all_exact_rules_checked": True,
            "all_surrogate_neighbours_exclude_target_category": True,
            "input_html_sha256": digest(args.atlas / "all-codes.html"),
            "input_summary_sha256": digest(args.atlas / "summary.json"),
            "input_views_sha256": digest(args.atlas / "all-view-codes.json"),
            "output_summary_sha256": digest(out / "summary.json"),
            "analysis_source_sha256": digest(__file__),
        },
    )
    print(
        json.dumps(
            {
                "cutoffs": [cutoff7, cutoff12],
                "rules": rules,
                "pairs": pairs,
                "surrogates": baselines,
                "sensitivity": sensitivity,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
