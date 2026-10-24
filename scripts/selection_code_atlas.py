"""Describe a frozen resident's validation codes using its verified source snapshot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch

    torch.set_num_threads(1)
    checkpoint_hash = digest(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    snapshot = (args.checkpoint.parent / "sources").resolve()
    for relative, expected in saved["binding"]["sources"].items():
        if digest(snapshot / relative) != expected:
            raise ValueError(f"Frozen source mismatch: {relative}")
    sys.path[:0] = [str(snapshot), str(snapshot / "src")]
    from experiments.object_selection.data import load
    from experiments.object_selection.model import SelectionConsumer, SelectionProducer
    from language_regularisation.analysis.figures import save_figure, use_headless
    from language_regularisation.common.provenance import module_hash, write_json

    if not Path(sys.modules[SelectionProducer.__module__].__file__).is_relative_to(snapshot):
        raise RuntimeError("Model was not imported from frozen source")
    if digest(args.dataset / "complete.json") != saved["binding"]["dataset_complete_sha256"]:
        raise ValueError("Dataset binding changed")
    cfg = saved["config"]
    if cfg.get("estimator", "softmax") != "softmax":
        raise ValueError("Atlas requires the selected softmax estimator")
    if saved["condition"] != "learned" or (cfg["slots"], cfg["alphabet"]) != (3, 4):
        raise ValueError("Atlas requires the learned three-by-four interface")
    if cfg.get("score_scale", 1.0) != 1.0:
        raise ValueError("This atlas is registered for the selected scale-one recipe")
    p = (
        SelectionProducer(slots=3, alphabet=4, score_normalisation=cfg.get("score_normalisation"))
        .to(args.device)
        .eval()
    )
    c = SelectionConsumer().to(args.device).eval()
    p.load_state_dict(saved["producer"])
    c.load_state_dict(saved["consumer"])
    assert module_hash(p) == saved["producer_hash"]
    assert module_hash(c) == saved["consumer_hash"]
    data = load(args.dataset, args.device, final=False)
    assert set(data) == {"train_fit", "train_outer_query", "val_id"}
    records = data["val_id"]
    ids = json.loads((args.checkpoint.parent / "validation-records.json").read_text())
    assert list(records.record_ids) == ids
    original = np.load(args.checkpoint.parent / "validation-trials.npz")
    rows, predictions = [], []
    with torch.no_grad():
        for start in range(0, len(records), 128):
            batch = records.batch(slice(start, start + 128), args.device)
            z = p(batch["goal"]).validate(hard=True)
            pred = c(batch["candidates"], z).argmax(-1).cpu().tolist()
            predictions.extend(pred)
            for raw, symbols, choice in zip(
                records.rows[start : start + 128], z.ids.cpu().tolist(), pred
            ):
                rows.append(
                    {
                        "id": raw["id"],
                        "goal_image": raw["goal"],
                        "factors": raw["factors"],
                        "code": "".join(map(str, symbols)),
                        "predicted": choice,
                        "target": raw["target"],
                    }
                )
    assert np.array_equal(predictions, original["identity_predicted"])
    assert np.array_equal([r["target"] for r in rows], original["target"])
    assert module_hash(p) == saved["producer_hash"] and module_hash(c) == saved["consumer_hash"]
    assert digest(args.checkpoint) == checkpoint_hash
    colours = ["red", "blue", "yellow", "green"]
    shapes = ["sphere", "tetrahedron", "cube", "octahedron"]
    sizes = [35, 45, 55, 65]
    palette = ["#7c3aed", "#0891b2", "#d97706", "#475569"]

    def name(f):
        return f"{colours[f[0]]} {sizes[f[1]]} mm {shapes[f[2]]}"

    by_code, by_category, image_codes = defaultdict(list), defaultdict(Counter), defaultdict(set)
    for row in rows:
        by_code[row["code"]].append(row)
        by_category[tuple(row["factors"])][row["code"]] += 1
        image_codes[row["goal_image"]].add(row["code"])
    ambiguous = {str(k): sorted(v) for k, v in image_codes.items() if len(v) > 1}
    categories = []
    for factors, counts in sorted(by_category.items()):
        modal = min(counts, key=lambda code: (-counts[code], code))
        categories.append(
            {
                "category": name(factors),
                "factors": list(factors),
                "modal_code": modal,
                "modal_count": counts[modal],
                "records": sum(counts.values()),
                "counts": dict(sorted(counts.items())),
            }
        )
    assert len(categories) == 56 and sum(r["records"] for r in categories) == 1120
    assert all(r["records"] == 20 for r in categories)
    atlas = []
    for code, members in sorted(by_code.items()):
        counts = Counter(tuple(r["factors"]) for r in members)
        representatives = []
        for factors, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            image_id = min(r["goal_image"] for r in members if tuple(r["factors"]) == factors)
            representatives.append(
                {
                    "category": name(factors),
                    "factors": list(factors),
                    "records": count,
                    "category_total": sum(by_category[factors].values()),
                    "goal_image": image_id,
                }
            )
        atlas.append({"code": code, "records": len(members), "categories": representatives})
    symbols = np.asarray([[int(t) for t in r["code"]] for r in rows])
    factors = np.asarray([r["factors"] for r in rows])
    associations = []
    for slot in range(3):
        for factor, label in enumerate(["colour", "size", "shape"]):
            counts = np.zeros((4, 4), dtype=float)
            np.add.at(counts, (symbols[:, slot], factors[:, factor]), 1)
            joint = counts / counts.sum()
            independent = joint.sum(1)[:, None] * joint.sum(0)[None, :]
            mask = joint > 0
            mi = float((joint[mask] * np.log2(joint[mask] / independent[mask])).sum())
            associations.append(
                {
                    "slot": slot + 1,
                    "factor": label,
                    "mutual_information_bits": mi,
                    "posthoc_majority_accuracy": float(counts.max(1).sum() / counts.sum()),
                    "counts": counts.astype(int).tolist(),
                }
            )
    pair_counts = Counter()
    adjacent, collisions = 0, []
    for left, right in itertools.combinations(categories, 2):
        distance = sum(a != b for a, b in zip(left["factors"], right["factors"]))
        overlap = sorted(set(left["counts"]) & set(right["counts"]))
        if distance == 1:
            adjacent += 1
            if overlap:
                collisions.append({"a": left["category"], "b": right["category"], "codes": overlap})
        if overlap:
            pair_counts[distance] += 1
    separation = {
        "one_factor_category_pairs": adjacent,
        "one_factor_pairs_with_any_observed_goal_code_overlap": len(collisions),
        "overlapping_pairs": collisions,
        "shared_code_pairs_by_factor_distance": dict(sorted(pair_counts.items())),
    }
    write_json(args.output / "category-separation.json", separation)
    parent_request = args.checkpoint.parent.parent / "request.json"
    recipe_commit = (
        json.loads(parent_request.read_text()).get("source_commit")
        if parent_request.exists()
        else None
    )
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "source_snapshot": str(snapshot),
        "source_commit_recipe": recipe_commit,
        "category_separation": separation,
        "partition": "val_id",
        "seed": cfg["seed"],
        "correct": int(original["identity_correct"].sum()),
        "records": len(rows),
        "unique_goal_images": len(image_codes),
        "unique_codes": len(atlas),
        "capacity": 64,
        "category_count": len(categories),
        "category_modal_agreement": sum(r["modal_count"] for r in categories) / len(rows),
        "single_code_categories": sum(len(r["counts"]) == 1 for r in categories),
        "batch_context_code_changes": ambiguous,
        "code_colours": dict(enumerate(palette)),
        "atlas": atlas,
        "categories": categories,
        "slot_factor_associations": associations,
        "final_tests_evaluated": False,
        "weights_updated": False,
        "interpretation": "One selected successful resident; colours label arbitrary symbol IDs. Counts are validation-record-weighted; labels are posthoc descriptors only.",
    }
    write_json(args.output / "atlas.json", report)
    write_json(args.output / "record-codes.json", rows)
    (args.output / "analysis_source.py").write_text(Path(__file__).read_text())
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    image_bank = np.load(args.dataset / "images.npy", mmap_mode="r")
    flat = []
    for row in atlas:
        for cat in row["categories"]:
            assert manifest["images"][cat["goal_image"]]["id"].startswith("val_id/goal/")
            flat.append(
                {
                    "code": row["code"],
                    "code_records": row["records"],
                    "category": cat["category"],
                    "category_records_with_code": cat["records"],
                    "category_total": cat["category_total"],
                    "representative_goal_image": cat["goal_image"],
                }
            )
    plt = use_headless()
    from matplotlib.patches import Rectangle

    def draw_code(ax, code, x, y, width=0.055, height=0.25, fontsize=11):
        for index, symbol in enumerate(code):
            ax.add_patch(
                Rectangle(
                    (x + index * width * 1.15, y),
                    width,
                    height,
                    facecolor=palette[int(symbol)],
                    edgecolor="none",
                )
            )
            ax.text(
                x + index * width * 1.15 + width / 2,
                y + height / 2,
                symbol,
                ha="center",
                va="center",
                color="white",
                fontsize=fontsize,
                fontweight="bold",
            )

    # Every occupied code is shown; four most frequent categories per code are pictured.
    nrows = (len(atlas) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(17, nrows * 1.35), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    for index, row in enumerate(atlas):
        ax = axes[index % nrows, index // nrows]
        draw_code(ax, row["code"], 0.005, 0.53, width=0.045, height=0.3)
        ax.text(0.005, 0.35, f"{row['records']} / 1,120 records", fontsize=8)
        ax.text(0.005, 0.17, f"{len(row['categories'])} categories", fontsize=8)
        if len(row["categories"]) > 4:
            ax.text(0.005, 0.02, f"4 pictured; +{len(row['categories']) - 4} in CSV", fontsize=7)
        for j, cat in enumerate(row["categories"][:4]):
            x = 0.20 + j * 0.20
            inset = ax.inset_axes([x, 0.43, 0.18, 0.57])
            inset.imshow(image_bank[cat["goal_image"]])
            inset.set_axis_off()
            f = cat["factors"]
            ax.text(x + 0.09, 0.28, f"{colours[f[0]]} · {sizes[f[1]]} mm", ha="center", fontsize=8)
            ax.text(x + 0.09, 0.13, shapes[f[2]], ha="center", fontsize=8)
            ax.text(
                x + 0.09,
                0.00,
                f"{cat['records']}/{cat['category_total']} → this code",
                ha="center",
                fontsize=7,
            )
    fig.subplots_adjust(top=0.91, bottom=0.04, hspace=0.32, wspace=0.08)
    fig.text(
        0.5,
        0.941,
        "Three symbols per code. Colours label symbol IDs only; they do not mean object colours.",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.014,
        "Every occupied code is shown. Examples use real validation goal images. Fractions count records of that category assigned this code.",
        ha="center",
        fontsize=9,
    )
    save_figure(
        fig,
        args.output / "code-atlas.pdf",
        title="Stage 1 code atlas · scheduled seed 1 · 100% ID validation",
        data=flat,
    )
    fig.suptitle(
        "Stage 1 code atlas · scheduled seed 1 · 100% ID validation", fontsize=19, weight="bold"
    )
    fig.savefig(args.output / "code-atlas.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    category_rows = []
    lookup = {tuple(r["factors"]): r for r in categories}
    for colour, ax in enumerate(axes.flat):
        ax.set_xlim(-0.9, 4)
        ax.set_ylim(-0.5, 4.5)
        ax.set_axis_off()
        ax.text(1.5, 4.25, colours[colour].upper(), ha="center", fontsize=16, weight="bold")
        for size in range(4):
            ax.text(size + 0.5, 3.98, f"{sizes[size]} mm", ha="center", fontsize=10)
        for shape in range(4):
            y = 3 - shape
            ax.text(-0.08, y + 0.45, shapes[shape], ha="right", va="center", fontsize=9)
            for size in range(4):
                row = lookup.get((colour, size, shape))
                if row is None:
                    ax.text(
                        size + 0.5,
                        y + 0.45,
                        "held out\nnot evaluated",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="#999999",
                    )
                    continue
                draw_code(
                    ax, row["modal_code"], size + 0.17, y + 0.35, width=0.2, height=0.3, fontsize=11
                )
                ax.text(
                    size + 0.5,
                    y + 0.12,
                    f"{row['modal_count']}/20 records",
                    ha="center",
                    fontsize=8,
                )
                category_rows.append(
                    {
                        "category": row["category"],
                        "modal_code": row["modal_code"],
                        "modal_records": row["modal_count"],
                        "records": row["records"],
                        "all_codes": json.dumps(row["counts"], sort_keys=True),
                    }
                )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.text(
        0.5,
        0.015,
        "Modal code per category; fractions expose view-dependent variation. Held-out categories remain unevaluated.",
        ha="center",
        fontsize=10,
    )
    save_figure(
        fig,
        args.output / "category-map.pdf",
        title="Modal validation code for all 56 ID categories",
        data=category_rows,
    )
    fig.suptitle("Which code does each category usually produce?", fontsize=18, weight="bold")
    fig.savefig(args.output / "category-map.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    with (args.output / "slot-factor-associations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["slot", "factor", "mutual_information_bits", "posthoc_majority_accuracy"],
        )
        writer.writeheader()
        writer.writerows({k: r[k] for k in writer.fieldnames} for r in associations)
    print(
        json.dumps({k: v for k, v in report.items() if k not in ["atlas", "categories"]}, indent=2)
    )
    print(
        json.dumps(
            [{**r, "categories": [c["category"] for c in r["categories"]]} for r in atlas], indent=2
        )
    )


if __name__ == "__main__":
    main()
