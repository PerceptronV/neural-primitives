"""Finite same-board/code conditional-entropy floor and acquisition NLL above it."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json
from scripts.run_shape_teachability import check_binding


def read(p):
    return json.loads(Path(p).read_text())


def conditional_entropy_floor(rows, codes):
    groups = defaultdict(Counter)
    for r in rows:
        code = tuple(map(int, codes[r["goal"]]))
        assert all(v >= 0 for v in code)
        groups[tuple(r["candidates"]), code][int(r["target"])] += 1
    total = len(rows)
    weighted = 0.0
    ambiguous = 0
    unavoidable = 0
    for counts in groups.values():
        n = sum(counts.values())
        weighted += sum(v * math.log(n / v) for v in counts.values())
        unavoidable += n - max(counts.values())
        ambiguous += len(counts) > 1
    return {
        "nll_floor_nats": weighted / total,
        "records": total,
        "board_code_groups": len(groups),
        "ambiguous_groups": ambiguous,
        "unavoidable_01_errors": unavoidable,
        "accuracy_ceiling": 1 - unavoidable / total,
        "scope": "Finite empirical floor conditioning on exact ordered candidate image IDs and hard code. Not a population entropy estimate.",
    }


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--acquisition", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--include-incomplete", action="store_true")
    a = ap.parse_args()
    source = a.acquisition
    out = a.output
    out.mkdir(exist_ok=False, parents=True)
    prepared = check_binding(source)
    cfg = read(source / "config.json")
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    datasets = {
        "old_id": manifest["splits"]["val_id"],
        "old_ood": manifest["splits"]["test_ood"],
        "bidirectional": read(source / "bidirectional.json"),
    }
    floors = {}
    table = []
    ledger = []
    curve_hashes = {}
    minimum_excess = float("inf")
    for label in cfg["conditions"]:
        codes = np.load(source / f"{label}-codes.npy")
        floors[label] = {}
        for split, rows in datasets.items():
            f = conditional_entropy_floor(rows, codes)
            floors[label][split] = f
            assert (
                f["accuracy_ceiling"]
                == prepared["conditions"][label]["collisions"][split]["ceiling"]
            )
        for seed in cfg["consumer_seeds"]:
            d = source / "learners" / f"{label}-{seed}"
            status = (
                read(d / "status.json") if (d / "status.json").exists() else {"stage": "unstarted"}
            )
            complete = status["stage"] == "complete"
            include = complete or a.include_incomplete
            ledger.append(
                {
                    "condition": label,
                    "consumer_seed": seed,
                    "stage": status["stage"],
                    "included": include and (d / "curve.json").exists(),
                }
            )
            if not include or not (d / "curve.json").exists():
                continue
            raw = (d / "curve.json").read_bytes()
            curve = json.loads(raw)
            curve_hashes[str(d / "curve.json")] = hashlib.sha256(raw).hexdigest()
            for r in curve:
                arrays = np.load(d / f"predictions-{r['updates']}.npz")
                for split, rows in datasets.items():
                    target = np.array([r["target"] for r in rows])
                    assert np.array_equal(target, arrays[split + "_target"])
                    accuracy = float((arrays[split + "_predicted"] == target).mean())
                    assert accuracy == r[split]["accuracy"]
                    nll = float(arrays[split + "_nll"].mean())
                    assert abs(nll - r[split]["nll"]) < 1e-10
                    floor = floors[label][split]["nll_floor_nats"]
                    excess = nll - floor
                    minimum_excess = min(minimum_excess, excess)
                    assert excess >= -1e-6, (label, seed, r["updates"], split, nll, floor)
                    initial = curve[0][split]["nll"]
                    initial_excess = initial - floor
                    table.append(
                        {
                            "condition": label,
                            "consumer_seed": seed,
                            "learner_complete": complete,
                            "updates": r["updates"],
                            "examples_seen": r["examples_seen"],
                            "evaluation": split,
                            "nll": nll,
                            "accuracy": accuracy,
                            "empirical_entropy_floor_nats": floor,
                            "excess_nll": excess,
                            "initial_nll": initial,
                            "nll_improvement_from_initial": initial - nll,
                            "fraction_of_initial_excess_reduced": (initial - nll) / initial_excess
                            if initial_excess > 1e-12
                            else None,
                        }
                    )
    write_json(out / "floors.json", floors)
    write_json(out / "learner-ledger.json", ledger)
    labels = ["original", *sorted(k for k in cfg["conditions"] if k != "original")]
    plt = use_headless()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for row, age in enumerate([32, cfg["updates"]]):
        for col, split in enumerate(datasets):
            ax = axes[row, col]
            for i, label in enumerate(labels):
                rr = [
                    r
                    for r in table
                    if r["condition"] == label and r["evaluation"] == split and r["updates"] == age
                ]
                if not rr:
                    continue
                floor = floors[label][split]["nll_floor_nats"]
                mean = float(np.mean([r["nll"] for r in rr]))
                ax.bar(
                    i, floor, color="#bd5b37", label="Empirical entropy floor" if i == 0 else None
                )
                ax.bar(
                    i,
                    mean - floor,
                    bottom=floor,
                    color="#367ca5",
                    alpha=0.75,
                    label="NLL above floor" if i == 0 else None,
                )
                ax.scatter(np.full(len(rr), i), [r["nll"] for r in rr], color="black", s=12)
                ax.text(i, mean + 0.025, f"n={len(rr)}", ha="center", fontsize=7)
            ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
            ax.set_title(f"{split}: {age}updates")
            ax.set_ylabel("NLL (nats)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "nll-decomposition.png", dpi=180)
    save_figure(
        fig,
        out / "nll-decomposition",
        title="Finite empirical CE floor plus excess; lower excess alone does not establish faster learning",
        data=table,
        close=True,
    )
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "nll_arrays_reconstructed": True,
            "all_excess_nll_nonnegative_with_tolerance": True,
            "tolerance_nats": 1e-6,
            "minimum_raw_excess_nll": minimum_excess if table else None,
            "records": len(table),
            "include_incomplete": a.include_incomplete,
            "curve_hashes": curve_hashes,
            "prepared_sha256": digest(source / "prepared.json"),
            "source_sha256": digest(__file__),
            "scope": "Finite empirical identity only. Candidate ID grouping may be finer than identical RGB. No population-entropy or novelty claim. Initial-NLL improvement is separately retained.",
        },
    )


if __name__ == "__main__":
    main()
