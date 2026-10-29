"""Verify a rendered grid3 corpus and export its complete labelled visual grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest, load
from experiments.object_selection.ontology import GRID3_SCHEMA
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load(args.dataset)  # Checksums, schema, split coverage; no final model inference.
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if manifest["schema"] != GRID3_SCHEMA:
        raise ValueError("This preview requires the grid3 ontology")
    for relative, expected in manifest["source_hashes"].items():
        if digest(args.dataset / "sources" / relative) != expected:
            raise ValueError("Archived source checksum mismatch")
    bank = np.load(args.dataset / "images.npy", mmap_mode="r")
    if bank.dtype != np.uint8 or bank.shape != (len(manifest["images"]), 128, 128, 3):
        raise ValueError("Unexpected rendered image bank")
    ontology = manifest["ontology"]
    held_out = {tuple(c) for c in ontology["ood_factors"]}
    lookup = {
        tuple(im["category"]): (i, im)
        for i, im in enumerate(manifest["images"])
        if im["id"].startswith("test_ood/candidate/") and im["id"].endswith("/0")
    }
    args.output.mkdir(parents=True, exist_ok=False)
    plt = use_headless()
    fig, axes = plt.subplots(3, 9, figsize=(15, 6))
    rows = []
    for shape in range(3):
        for colour in range(3):
            for size in range(3):
                factors = (colour, size, shape)
                i, image = lookup[factors]
                ood = factors in held_out
                ax = axes[shape, colour * 3 + size]
                ax.imshow(bank[i])
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_linewidth(3 if ood else 0.5)
                    spine.set_color("#bc2544" if ood else "#bbbbbb")
                if shape == 0:
                    ax.set_title(f"{ontology['colour'][colour]}\n{ontology['size'][size]}")
                if colour == 0 and size == 0:
                    ax.set_ylabel(ontology["shape"][shape], fontsize=12)
                if ood:
                    ax.text(
                        0.5,
                        0.03,
                        "OOD",
                        transform=ax.transAxes,
                        ha="center",
                        color="white",
                        bbox={"facecolor": "#bc2544", "edgecolor": "none", "pad": 2},
                    )
                rows.append(
                    {
                        "shape": ontology["shape"][shape],
                        "colour": ontology["colour"][colour],
                        "size": ontology["size"][size],
                        "diameter_mm": 1000 * image["diameters"][size],
                        "split": "OOD" if ood else "ID",
                        "image_id": image["id"],
                        "image_seed": image["seed"],
                        "bank_index": i,
                    }
                )
    fig.tight_layout()
    title = "27 combinations: 23 ID and 4 OOD (outlined) — fixed camera scale"
    save_figure(fig, args.output / "grid.pdf", title=title, data=rows)
    fig.savefig(args.output / "grid.png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    write_json(
        args.output / "verification.json",
        {
            "manifest_sha256": digest(args.dataset / "manifest.json"),
            "complete_sha256": digest(args.dataset / "complete.json"),
            "script_sha256": digest(Path(__file__)),
            "images": len(bank),
            "records": {s: len(r) for s, r in manifest["splits"].items()},
            "loaded_training_splits": sorted(data),
            "source_snapshots_verified": True,
            "id_categories": 23,
            "ood_categories": 4,
            "training_launched": False,
            "model_inference": False,
        },
    )


if __name__ == "__main__":
    main()
