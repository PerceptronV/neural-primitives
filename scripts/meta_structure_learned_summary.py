"""Summarise the completed fixed lossless follow-up without selecting outcomes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.common.provenance import write_json


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    assert read(args.run / "status.json")["stage"] == "complete"
    verification = args.run / "report/verification.json"
    assert read(verification)["passed"]
    source_csv = args.run / "report/learned-bijection-acquisition.csv"
    with source_csv.open() as handle:
        rows = list(csv.DictReader(handle))
    indexed = {}
    for row in rows:
        key = (
            int(row["parent_seed"]), row["condition"], int(row["consumer_seed"]),
            row["evaluation"], int(row["updates"]),
        )
        assert key not in indexed
        indexed[key] = {k: float(row[k]) for k in ["accuracy", "nll"]}
    assert len(indexed) == 2 * 3 * 3 * 3 * 9
    summary, paired, remapping = [], [], []
    for parent in [0, 1]:
        cfg = read(args.run / f"parent{parent}/config.json")
        permutation = np.array(read(args.run / f"parent{parent}/permutation.json")["mapping"])
        assert np.array_equal(np.sort(permutation), np.arange(256))
        codes = np.load(Path(cfg["baseline_acquisition"]) / "original-codes.npy")
        valid = (codes >= 0).all(1)
        assert np.all(valid | (codes == -1).all(1))
        ids = codes[valid] @ np.array([64, 16, 4, 1])
        observed = np.unique(ids)
        remapping.append({
            "parent_seed": parent,
            "all_message_ids": 256,
            "changed_all_message_ids": int((permutation != np.arange(256)).sum()),
            "observed_unique_ids": len(observed),
            "changed_observed_unique_ids": int((permutation[observed] != observed).sum()),
            "valid_cached_goal_rows": len(ids),
            "changed_cached_goal_rows": int((permutation[ids] != ids).sum()),
            "scope": "Cached valid goal-bank rows; descriptive coverage, not an independent evaluation sample.",
        })
        for split in ["old_id", "old_ood", "bidirectional"]:
            for age in [32, 16384]:
                for condition in ["identity", "random", "learned"]:
                    values = []
                    for seed in [3100, 3101, 3102]:
                        final = indexed[parent, condition, seed, split, age]
                        initial = indexed[parent, condition, seed, split, 0]
                        values.append({
                            "accuracy_percent": 100 * final["accuracy"],
                            "total_nll": final["nll"],
                            "initial_nll": initial["nll"],
                            "nll_improvement_from_initial": initial["nll"] - final["nll"],
                        })
                    summary.append({
                        "parent_seed": parent, "evaluation": split, "updates": age,
                        "condition": condition, "consumer_seeds": [3100, 3101, 3102],
                        "mean": {k: float(np.mean([v[k] for v in values])) for k in values[0]},
                        "per_consumer": values,
                    })
                for control in ["identity", "random"]:
                    effects = []
                    for seed in [3100, 3101, 3102]:
                        learned = indexed[parent, "learned", seed, split, age]
                        base = indexed[parent, control, seed, split, age]
                        initial_l = indexed[parent, "learned", seed, split, 0]
                        initial_b = indexed[parent, control, seed, split, 0]
                        effects.append({
                            "accuracy_pp": 100 * (learned["accuracy"] - base["accuracy"]),
                            "total_nll_difference": learned["nll"] - base["nll"],
                            "extra_nll_improvement_from_initial":
                                initial_l["nll"] - learned["nll"] - initial_b["nll"] + base["nll"],
                        })
                    paired.append({
                        "parent_seed": parent, "evaluation": split, "updates": age,
                        "control": control, "consumer_seeds": [3100, 3101, 3102],
                        "mean": {k: float(np.mean([v[k] for v in effects])) for k in effects[0]},
                        "per_consumer": effects,
                    })
    args.output.mkdir(exist_ok=False, parents=True)
    write_json(args.output / "summary.json", {
        "conditions": summary, "paired_learned_minus_control": paired,
        "effective_remapping": remapping,
        "scope": "Adaptive fixed-protocol follow-up: two independently trained parent generators, one outer seed each, three paired fresh interpreters; no selection. All 128 updates and final maps retained. Finite information floors exactly invariant, as checked by the bound primary report. Accuracy and NLL are different outcomes; NLL improvement always subtracts each condition's own initial NLL.",
    })
    write_json(args.output / "verification.json", {
        "passed": True, "source_sha256": digest(__file__),
        "bound_report_verification_sha256": digest(verification),
        "source_csv_sha256": digest(source_csv), "all_486_rows_accounted_for": True,
    })


if __name__ == "__main__":
    main()
