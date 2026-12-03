"""Post-hoc loss-tail and target-probability audit from existing final prediction arrays."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.common.provenance import write_json
from scripts.run_shape_teachability import check_binding


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--acquisition", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    out = a.output
    out.mkdir(exist_ok=False, parents=True)
    check_binding(a.acquisition)
    cfg = read(a.acquisition / "config.json")
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    boards = {
        "old_id": manifest["splits"]["val_id"],
        "old_ood": manifest["splits"]["test_ood"],
        "bidirectional": read(a.acquisition / "bidirectional.json"),
    }
    table, bindings = [], []
    for label in cfg["conditions"]:
        for seed in cfg["consumer_seeds"]:
            folder = a.acquisition / "learners" / f"{label}-{seed}"
            assert read(folder / "status.json")["stage"] == "complete"
            prediction_path = folder / f"predictions-{cfg['updates']}.npz"
            predictions = np.load(prediction_path)
            bindings.append(
                {
                    "condition": label,
                    "consumer_seed": seed,
                    "predictions_sha256": digest(prediction_path),
                }
            )
            curve = read(folder / "curve.json")[-1]
            for split, board_rows in boards.items():
                target = np.array([r["target"] for r in board_rows])
                assert np.array_equal(target, predictions[split + "_target"])
                correct = predictions[split + "_predicted"] == target
                nll = predictions[split + "_nll"].astype(np.float64)
                assert abs(float(nll.mean()) - curve[split]["nll"]) < 1e-10
                assert float(correct.mean()) == curve[split]["accuracy"]
                assert np.isfinite(nll).all() and (nll >= -1e-6).all()
                assert (nll[correct] <= math.log(7) + 1e-5).all()
                assert (nll[~correct] >= math.log(2) - 1e-5).all()
                partitions = {"all": np.ones(len(target), dtype=bool)}
                if split == "bidirectional":
                    partitions.update(
                        {
                            g: np.array([r["group"] == g for r in board_rows])
                            for g in ["id_id", "mixed", "ood_ood"]
                        }
                    )
                    assert sum(int(p.sum()) for k, p in partitions.items() if k != "all") == len(
                        target
                    )
                for partition, mask in partitions.items():
                    losses = nll[mask]
                    outcomes = correct[mask]
                    total = losses.sum()
                    sorted_losses = np.sort(losses)[::-1]
                    r = {
                        "condition": label,
                        "consumer_seed": seed,
                        "evaluation": split,
                        "partition": partition,
                        "records": int(mask.sum()),
                        "accuracy": float(outcomes.mean()),
                        "nll": float(losses.mean()),
                        "partition_share_of_all_NLL": float(total / nll.sum()) if nll.sum() else 0,
                        "error_share_of_partition_NLL": float(losses[~outcomes].sum() / total)
                        if total
                        else 0,
                        "top_1pct_share_of_partition_NLL": float(
                            sorted_losses[: max(1, math.ceil(0.01 * len(losses)))].sum() / total
                        )
                        if total
                        else 0,
                        "top_01pct_share_of_partition_NLL": float(
                            sorted_losses[: max(1, math.ceil(0.001 * len(losses)))].sum() / total
                        )
                        if total
                        else 0,
                    }
                    for q in [0.5, 0.9, 0.95, 0.99, 0.999, 1]:
                        r[f"nll_quantile_{q}"] = float(np.quantile(losses, q))
                    for threshold in [5, 10, 50, 100]:
                        r[f"fraction_nll_above_{threshold}"] = float((losses > threshold).mean())
                    for outcome, subset in [("correct", outcomes), ("error", ~outcomes)]:
                        ll = losses[subset]
                        r[outcome + "_records"] = len(ll)
                        r[outcome + "_mean_nll"] = float(ll.mean()) if len(ll) else None
                        r[outcome + "_mean_target_probability"] = (
                            float(np.exp(-ll).mean()) if len(ll) else None
                        )
                        r[outcome + "_median_target_probability"] = (
                            float(np.exp(-np.median(ll))) if len(ll) else None
                        )
                        r[outcome + "_geometric_mean_target_probability"] = (
                            float(np.exp(-ll.mean())) if len(ll) else None
                        )
                    table.append(r)
    with (out / "loss-tails.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    summary = []
    keys = [
        k for k, v in table[0].items() if isinstance(v, (int, float)) and k not in ["consumer_seed"]
    ]
    for label in cfg["conditions"]:
        for split in boards:
            for partition in (
                ["all", "id_id", "mixed", "ood_ood"] if split == "bidirectional" else ["all"]
            ):
                rr = [
                    r
                    for r in table
                    if r["condition"] == label
                    and r["evaluation"] == split
                    and r["partition"] == partition
                ]
                assert len(rr) == 3
                summary.append(
                    {
                        "condition": label,
                        "evaluation": split,
                        "partition": partition,
                        "consumer_seeds": cfg["consumer_seeds"],
                        "mean_of_per_D_metrics": {
                            k: float(np.mean([r[k] for r in rr]))
                            if all(r[k] is not None for r in rr)
                            else None
                            for k in keys
                        },
                    }
                )
    write_json(out / "summary.json", summary)
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "all_arrays_reconstructed": True,
            "correct_target_probability_at_least_one_seventh": True,
            "error_target_probability_at_most_one_half": True,
            "bindings": bindings,
            "prepared_sha256": digest(a.acquisition / "prepared.json"),
            "source_sha256": digest(__file__),
            "scope": "Post-hoc descriptive loss-tail audit on the complete fixed final endpoints. Target probability exp(-NLL), not predicted winning-class probability. No max-confidence/ECE claim; conditional correct/error sets differ across models. All individual D metrics retained; means are over three paired interpreters, not pooled independent trials.",
        },
    )


if __name__ == "__main__":
    main()
