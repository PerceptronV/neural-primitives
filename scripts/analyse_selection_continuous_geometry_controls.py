"""Posthoc centroid and colour-conditioned size controls for frozen continuous latents."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.run import factory, status
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json
from scripts.analyse_selection_continuous_geometry import (
    DATASET,
    DECODER,
    PARENT,
    bootstrap_context_mean,
    centroids,
    change_pairs,
    cosine,
)


def conditional_size_directions(fit_means):
    shared, transitions = {}, {}
    for colour in range(4):
        selected = {key: value for key, value in fit_means.items() if key[0] == colour}
        adjacent = []
        for low in range(4):
            for high in range(low + 1, 4):
                deltas = [v for _, _, v in change_pairs(selected, 1, low, high)]
                assert deltas
                transitions[colour, low, high] = np.mean(deltas, axis=0)
                if high == low + 1:
                    adjacent.extend(deltas)
        shared[colour] = np.mean(adjacent, axis=0)
    return shared, transitions


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--decoder", type=Path, default=DECODER)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    status(args.output, "verifying")
    assert json.loads((args.analysis / "status.json").read_text())["stage"] == "complete"
    source = json.loads((args.analysis / "request.json").read_text())
    assert all(digest(path) == sha for path, sha in source["hashes"].items())
    arrays = {
        s: np.load(args.analysis / f"{s}-latents.npz") for s in ["train_fit", "val_id", "test_ood"]
    }
    fit = centroids(arrays["train_fit"]["values"], arrays["train_fit"]["factors"])
    combined = centroids(
        np.concatenate([arrays[s]["values"] for s in ["val_id", "test_ood"]]),
        np.concatenate([arrays[s]["factors"] for s in ["val_id", "test_ood"]]),
    )
    shared, transitions = conditional_size_directions(fit)
    rows = []
    for low in range(3):
        for left, right, delta in change_pairs(combined, 1, low, low + 1):
            rows.append(
                {
                    "left": list(map(int, left)),
                    "right": list(map(int, right)),
                    "context": [int(left[0]), int(left[2])],
                    "partition": "ID" if left in fit and right in fit else "touches_OOD",
                    "cosine": cosine(delta, shared[left[0]]),
                }
            )
    alignment = {
        label: bootstrap_context_mean(
            [r for r in rows if label == "all" or r["partition"] == label], "cosine"
        )
        for label in ["all", "ID", "touches_OOD"]
    }
    matrix = [[cosine(shared[i], shared[j]) for j in range(4)] for i in range(4)]
    parent = torch.load(args.parent / "checkpoint.pt", map_location="cpu", weights_only=False)
    saved = torch.load(args.decoder, map_location="cpu", weights_only=False)
    assert saved["producer_hash"] == parent["producer_hash"]
    assert str(args.parent / "checkpoint.pt") in source["hashes"]
    assert str(args.decoder) in source["hashes"]
    c = factory("continuous", parent["config"])().to(args.device)
    c.load_state_dict(saved["consumer"])
    c.eval()
    assert module_hash(c) == saved["consumer_hash"]
    for parameter in c.parameters():
        parameter.requires_grad_(False)
    assert digest(DATASET / "complete.json") == source["dataset_complete_sha256"]
    records = load(DATASET, final=True)["test_ood"]
    targets = np.array([r["target"] for r in records.rows])

    def predict(indices, values):
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(indices), 128):
                batch = records.batch(indices[start : start + 128], args.device)
                z = torch.as_tensor(
                    values[start : start + 128], dtype=torch.float32, device=args.device
                ).reshape(-1, 4, 4)
                code = Program(
                    z, torch.ones(z.shape[:2], dtype=torch.bool, device=args.device), "continuous"
                ).validate()
                score = c(batch["candidates"], code)
                assert torch.isfinite(score).all()
                predictions.extend(score.argmax(-1).cpu().tolist())
        return np.array(predictions)

    controls = {}
    trial_arrays = {}
    means = np.stack([combined[tuple(r["factors"])] for r in records.rows])
    pred = predict(list(range(len(records))), means)
    controls["real_target_centroid"] = {
        "correct": int((pred == targets).sum()),
        "records": len(pred),
        "accuracy": float((pred == targets).mean()),
    }
    trial_arrays.update(centroid_predicted=pred, centroid_values=means, target=targets)
    original = np.load(args.analysis / "size-edit-trials.npz")
    indices = original["record_index"]
    source_f = original["source_factors"]
    common, paired = [], []
    for i, f in zip(indices, source_f):
        colour, low, shape = map(int, f)
        high = records.rows[i]["factors"][1]
        assert low < high and (colour, low, shape) in fit
        base = fit[colour, low, shape]
        common.append(base + (high - low) * shared[colour])
        paired.append(base + transitions[colour, low, high])
    for name, values in [
        ("colour_conditioned_step", np.stack(common)),
        ("colour_conditioned_transition", np.stack(paired)),
    ]:
        pred = predict(indices, values)
        hit = pred == targets[indices]
        controls[name] = {
            "correct": int(hit.sum()),
            "records": len(hit),
            "accuracy": float(hit.mean()),
        }
        trial_arrays[name + "_predicted"] = pred
        trial_arrays[name + "_values"] = values
    trial_arrays.update(record_index=indices, source_factors=source_f)
    np.savez_compressed(args.output / "control-trials.npz", **trial_arrays)
    noise = {}
    for split, a in arrays.items():
        z, f = a["values"], a["factors"]
        m = centroids(z, f)
        residual = np.stack([v - m[tuple(k)] for v, k in zip(z, f)])
        noise[split] = float((residual**2).sum() / ((z - z.mean(0)) ** 2).sum())
    report = {
        "posthoc": True,
        "alignment": alignment,
        "per_colour_size_direction_cosines": matrix,
        "rows": rows,
        "decoder_controls": controls,
        "within_category_fraction_total_variance": noise,
        "weights_updated": False,
        "test_id_evaluated": False,
    }
    assert module_hash(c) == saved["consumer_hash"]
    assert all(digest(path) == sha for path, sha in source["hashes"].items())
    assert digest(DATASET / "complete.json") == source["dataset_complete_sha256"]
    np.savez_compressed(
        args.output / "fit-only-conditional-directions.npz",
        shared=np.stack([shared[i] for i in range(4)]),
        keys=np.array(list(transitions)),
        values=np.stack(list(transitions.values())),
    )
    write_json(args.output / "summary.json", report)
    write_json(
        args.output / "request.json",
        {
            "parent_analysis_summary_sha256": digest(args.analysis / "summary.json"),
            "source_sha256": digest(__file__),
            "historical_bindings_verified": True,
        },
    )
    shutil.copyfile(__file__, args.output / "analysis_source.py")
    status(args.output, "complete")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
