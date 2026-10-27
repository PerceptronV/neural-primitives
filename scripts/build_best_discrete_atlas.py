"""Local, verified ID/OOD code atlas for the best fixed-endpoint discrete model."""

import base64
import io
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.object_selection.data import digest
from language_regularisation.common.provenance import write_json
from scripts.analyse_selection_continuous_geometry import centroids, geometry
from scripts.analyse_selection_continuous_geometry_controls import conditional_size_directions
from scripts.analyse_selection_disentanglement import FACTORS, NAMES, association

ROOT = Path("runs/object-selection-20261027-best-discrete-code-atlas-v1")
PARENT = Path("runs/object-selection-20261026-joint-grid-missing-v1/slots16_alphabet8")
OOD = PARENT.parent / "resident-ood/slots16_alphabet8"
DATASET = Path("runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset")


def read(path):
    return json.loads(Path(path).read_text())


def main():
    out = ROOT / "atlas"
    out.mkdir(parents=True, exist_ok=False)
    analysis = ROOT / "analysis"
    assert read(analysis / "status.json")["stage"] == "complete"
    request = read(analysis / "request.json")
    checkpoint_hash = digest(PARENT / "checkpoint.pt")
    assert (
        checkpoint_hash
        == request["checkpoint_sha256"]
        == "e233f9b5cfe5058e48976beffb3545f8d60bf7fb8b6dcd10ecb4bdf0ed68af9d"
    )
    assert digest(DATASET / "complete.json") == request["dataset_complete_sha256"]
    assert all(digest(Path(k)) == v for k, v in request["sources"].items())
    grid_path = Path("runs/object-selection-20261026-complete-grid-v1/grid.json")
    extra_path = Path("runs/object-selection-20261026-joint-slots32-alphabet64-v1/comparison.json")
    grid = read(grid_path)["rows"] + read(extra_path)["rows"]
    # Some comparison exports carry references as well; key by architecture.
    unique = {}
    for row in grid:
        key = (row["slots"], row["alphabet"])
        if key in unique:
            assert row["ood_accuracy"] == unique[key]["ood_accuracy"]
        unique[key] = row
    assert len(unique) == 20
    ranked = sorted(unique.values(), key=lambda r: (-r["ood_accuracy"], r["slots"], r["alphabet"]))
    assert (ranked[0]["slots"], ranked[0]["alphabet"], ranked[0]["ood_correct"]) == (16, 8, 948)
    manifest = read(DATASET / "manifest.json")
    bank = np.load(DATASET / "images.npy", mmap_mode="r")
    report = read(analysis / "summary.json")
    samples = {s: np.load(analysis / f"{s}-codes.npz") for s in ["train_fit", "val_id", "test_ood"]}
    predictions = {
        "val_id": np.load(PARENT / "validation-trials.npz"),
        "test_ood": np.load(OOD / "trials.npz"),
    }
    expected_ids = {
        "val_id": read(PARENT / "validation-records.json"),
        "test_ood": read(OOD / "record-ids.json"),
    }
    cards = []
    category_stats = {}
    for split in ["val_id", "test_ood"]:
        sample = samples[split]
        mapping = dict(zip(sample["image_ids"].tolist(), sample["codes"].tolist()))
        records = manifest["splits"][split]
        assert [r["id"] for r in records] == expected_ids[split]
        targets = np.array([r["target"] for r in records])
        trials = predictions[split]
        assert np.array_equal(trials["target"], targets)
        correct = trials["identity_predicted"] == targets
        assert np.array_equal(correct, trials["identity_correct"])
        assert int(correct.sum()) == (5824 if split == "val_id" else 948)
        if split == "test_ood":
            assert np.array_equal(
                trials["channel_values"].argmax(-1), [mapping[r["goal"]] for r in records]
            )
        for factors in sorted(set(map(tuple, sample["factors"]))):
            indices = np.where((sample["factors"] == factors).all(1))[0]
            assert len(indices) == 8
            views = []
            for i in indices:
                image_id = int(sample["image_ids"][i])
                assert tuple(manifest["images"][image_id]["category"]) == factors
                assert manifest["images"][image_id]["id"].startswith(split + "/goal/")
                stream = io.BytesIO()
                Image.fromarray(bank[image_id]).save(stream, format="JPEG", quality=85)
                code = list(map(int, sample["codes"][i]))
                views.append(
                    {
                        "image_id": image_id,
                        "image_name": manifest["images"][image_id]["id"],
                        "code": code,
                        "image": "data:image/jpeg;base64,"
                        + base64.b64encode(stream.getvalue()).decode(),
                    }
                )
            counts = Counter(tuple(v["code"]) for v in views)
            modal = min(counts, key=lambda c: (-counts[c], c))
            c, size, shape = map(int, factors)
            category = f"c{c}s{size}h{shape}"
            group = [i for i, r in enumerate(records) if r["task"] == category]
            assert len(group) == (104 if split == "val_id" else 128)
            entry = {
                "id": category,
                "factors": [c, size, shape],
                "split": "ID" if split == "val_id" else "OOD",
                "colour": NAMES[0][c],
                "size": NAMES[1][size],
                "shape": NAMES[2][shape],
                "label": f"{NAMES[0][c]} {NAMES[1][size]} {NAMES[2][shape]}",
                "views": views,
                "modal": list(modal),
                "modal_views": counts[modal],
                "variants": [
                    {"code": list(k), "count": n}
                    for k, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
                ],
                "correct": int(correct[group].sum()),
                "records": len(group),
            }
            cards.append(entry)
            category_stats[category] = {k: v for k, v in entry.items() if k != "views"}
    cards.sort(key=lambda c: (c["factors"][0], c["factors"][2], c["factors"][1]))
    assert len(cards) == 64 and Counter(c["split"] for c in cards) == {"ID": 56, "OOD": 8}
    codes = np.concatenate([samples[s]["codes"] for s in ["val_id", "test_ood"]])
    factors = np.concatenate([samples[s]["factors"] for s in ["val_id", "test_ood"]])
    fit = samples["train_fit"]
    onehot = np.eye(8)[codes].reshape(len(codes), -1)
    fit_onehot = np.eye(8)[fit["codes"]].reshape(len(fit["codes"]), -1)
    geom, weights = geometry(fit_onehot, fit["factors"], onehot, factors)
    shared, _ = conditional_size_directions(centroids(fit_onehot, fit["factors"]))
    conditional = {
        "size_direction_cosines_by_colour": [
            [
                float(
                    np.dot(shared[i], shared[j])
                    / (np.linalg.norm(shared[i]) * np.linalg.norm(shared[j]))
                )
                for j in range(4)
            ]
            for i in range(4)
        ]
    }
    slot_metrics = []
    for slot in range(16):
        counts = np.bincount(codes[:, slot], minlength=8).astype(float) / len(codes)
        entropy = float(-(counts[counts > 0] * np.log2(counts[counts > 0])).sum())
        for j, factor in enumerate(FACTORS):
            info = association(codes[:, slot], factors[:, j])
            slot_metrics.append(
                {
                    "slot": slot + 1,
                    "factor": factor,
                    "slot_entropy_bits": entropy,
                    **info,
                    "fraction_slot_entropy_explained": info["mi_bits"] / entropy
                    if entropy
                    else 0.0,
                    "conditional_slot_entropy_bits": entropy - info["mi_bits"],
                }
            )
    extension = {
        "ranking": ranked,
        "selection": "Original16x8 fixed24000 endpoint; 32x4 intermediate12000 ties OOD but not the fixed endpoint winner",
        "category_stats": category_stats,
        "canonical_onehot_geometry": geom,
        "canonical_onehot_conditional_size": conditional,
        "slot_metrics": slot_metrics,
        "weights_updated": False,
        "test_id_evaluated": False,
        "onehot_caveat": "Canonical one-hot marginal centroids are descriptive, not valid emitted hard codes; never interpret symbol numbers as ordered magnitudes.",
    }
    np.savez_compressed(out / "canonical-onehot-fit.npz", additive_weights=weights)
    write_json(out / "analysis-extension.json", extension)
    table = []
    for slot in range(16):
        row = [x for x in slot_metrics if x["slot"] == slot + 1]
        table.append({"slot": slot + 1, **{r["factor"]: r["fraction_factor_entropy"] for r in row}})
    payload = {
        "classes": cards,
        "slot_information": table,
        "checkpoint_sha256": checkpoint_hash,
        "summary": {
            "id_accuracy": 1.0,
            "ood_accuracy": 948 / 1024,
            "slots": 16,
            "alphabet": 8,
            "unique_id_codes": report["descriptions"]["val_id"]["unique_codes"],
            "unique_ood_codes": report["descriptions"]["test_ood"]["unique_codes"],
        },
    }
    template = Path("scripts/selection_discrete_atlas.html")
    html = template.read_text().replace("__ATLAS_DATA__", json.dumps(payload).replace("</", "<\\/"))
    (out / "index.html").write_text(html)
    write_json(out / "codes.json", payload)
    for src in [Path(__file__), template]:
        shutil.copyfile(src, out / src.name)
    write_json(
        out / "request.json",
        {
            "checkpoint_sha256": checkpoint_hash,
            "analysis_summary_sha256": digest(analysis / "summary.json"),
            "builder_sha256": digest(__file__),
            "template_sha256": digest(template),
            "dataset_complete_sha256": digest(DATASET / "complete.json"),
            "ranking_sources": {str(p): digest(p) for p in [grid_path, extra_path]},
            "html_sha256": digest(out / "index.html"),
            "classes": 64,
            "views": 512,
            "scope": "Local only; all ID/OOD combinations and observed view-specific hard codes; no uploads",
        },
    )
    assert digest(PARENT / "checkpoint.pt") == checkpoint_hash
    assert all(digest(Path(k)) == v for k, v in request["sources"].items())
    print(
        json.dumps(
            {
                "classes": len(cards),
                "slots": 16,
                "canonical_onehot_variance": geom["variance_fractions"],
                "slot_metrics": slot_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
