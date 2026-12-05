"""Compare all subsets of the five original NLI architecture changes at 6,000 updates."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

from nli_cumulative_smoke import ENDPOINT, PILOT, UPSTREAM, write
from nli_encoder_ablation_report import predict
from nli_five_change_ablation import model_for
from nli_pilot_data import digest
from nli_pilot_models import PilotModel


DEFAULT_REF = Path("runs/nli-five-change-author-reference-20261205-v1")
FROZEN = Path("runs/nli-example-encoder-factorial-20261205-v1/evaluation")
SEEDS = (0, 1, 2)
CELLS = tuple("".join(flags) for flags in product("01", repeat=5))
FACTORS = ("add_instruction", "pre_head_norm", "tie_values", "lab_example_encoder", "interpreter_init")
METRICS = ("primary", "fresh")


def read_banks():
    previous = json.loads((FROZEN / "report.json").read_text())
    assert digest(FROZEN / "fresh.npz") == previous["fresh_archive_sha256"]
    assert digest(PILOT / "data.npz") == previous["training_archive_sha256"]
    with np.load(FROZEN / "fresh.npz") as f, np.load(PILOT / "data.npz") as p:
        banks = {"primary": (p["d1_x"], p["d1_y"]), "fresh": (f["x"], f["y"])}
        ids = f["function_id"]
    names = json.loads((PILOT / "data.json").read_text())["function_witnesses_by_id"]
    groups = {int(i): names[int(i)][0][0] for i in np.unique(ids)}
    assert len(groups) == 6 and len(set(groups.values())) == 6
    assert all((ids == i).sum() == 256 for i in groups)
    tensors = {key: tuple(torch.as_tensor(a, dtype=torch.long) for a in pair)
               for key, pair in banks.items()}
    return tensors, ids, groups


def score(arm, seed, folder, banks, group_ids, group_names, output):
    receipt = json.loads((folder / f"seed-{seed}.json").read_text())
    assert receipt["seed"] == seed and receipt["n"] == len(banks["primary"][0])
    assert receipt["history"][-1]["update"] == ENDPOINT
    checkpoint = folder / f"seed-{seed}.pt"
    net = PilotModel("lab", UPSTREAM) if arm == "author" else model_for(arm)
    net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
    net.eval()
    stored = np.asarray(receipt["predictions"], dtype=np.int64)
    query = banks["primary"][1][:, -1].numpy()
    assert stored.shape == query.shape and stored.min() >= 0 and stored.max() < 10
    primary = int((stored == query).all(1).sum())
    assert primary == receipt["history"][-1]["exact"]
    if arm == "author":
        original = json.loads((PILOT / f"training/lab/seed-{seed}.json").read_text())
        history = {h["update"]: h for h in original["history"]}
        for h in receipt["history"]:
            ref = history[h["update"]]
            assert (h["exact"], h["loss"]) == (ref["id"], ref["loss"])
    native = {name: predict(net, *pair) for name, pair in banks.items()}
    fresh = (native["fresh"] == banks["fresh"][1][:, -1].numpy()).all(1)
    by_op = {name: int(fresh[group_ids == group].sum()) for group, name in group_names.items()}
    np.savez_compressed(output / f"{arm}-seed-{seed}.npz", **native)
    return dict(arm=arm, seed=seed, primary=primary, fresh=int(fresh.sum()),
                cpu_primary_exact=int((native["primary"] == query).all(1).sum()),
                cpu_changed_lists=int((native["primary"] != stored).any(1).sum()),
                checkpoint_sha256=digest(checkpoint), by_function=by_op)


def subset(left, right):
    return all(a == "0" or b == "1" for a, b in zip(left, right, strict=True))


def criterion(passing):
    return {
        "count": len(passing), "passing": sorted(passing),
        "minimal": sorted(cell for cell in passing if not any(
            other != cell and subset(other, cell) for other in passing)),
        "required_in_all_passing": [factor for i, factor in enumerate(FACTORS)
                                    if passing and all(cell[i] == "1" for cell in passing)]}


def analyse(rows, sizes):
    metrics = {arm: {k: [rows[arm, seed][k] for seed in SEEDS] for k in METRICS}
               for arm in (*CELLS, "author") if all((arm, s) in rows for s in SEEDS)}
    totals = {arm: {k: sum(counts) for k, counts in scores.items()} for arm, scores in metrics.items()}
    report = {"seed_counts": metrics, "pooled": totals}
    complete = all(arm in metrics for arm in (*CELLS, "author"))
    report["complete"] = complete
    if not complete:
        return report
    passed = {k: {c for c in CELLS if totals[c][k] >= totals["author"][k]} for k in METRICS}
    report["thresholds"] = {k: criterion(passed[k]) for k in METRICS}
    report["thresholds"]["both"] = criterion(passed["fresh"] & passed["primary"])
    report["drop_one"] = {}
    for ref in ("11110", "11111"):
        report["drop_one"][ref] = {FACTORS[i]: c for i in range(5) if ref[i] == "1"
                                   for c in [ref[:i] + "0" + ref[i + 1:]]}
    report["effects"] = {}
    for i, factor in enumerate(FACTORS):
        off = [cell for cell in CELLS if cell[i] == "0"]
        on = [cell[:i] + "1" + cell[i + 1:] for cell in off]
        effects = {}
        for k in METRICS:
            differences = np.array([np.subtract(metrics[b][k], metrics[a][k])
                                    for a, b in zip(off, on)]) * (100 / sizes[k])
            high = max(totals[c][k] for c in off)
            effects[k] = {"mean_pp": float(differences.mean()),
                          "per_seed_mean_pp": differences.mean(0).tolist(),
                          "best_without": [c for c in off if totals[c][k] == high],
                          "background_pp": {a: float(v) for a, v in zip(off, differences.mean(1))}}
        report["effects"][factor] = effects
    return report


def export(out, rows, report):
    write(out / "report.json", report)
    if not rows:
        return
    fields = ("arm", "seed", "primary", "fresh", "cpu_primary_exact", "cpu_changed_lists",
              "checkpoint_sha256")
    with (out / "accuracy.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(row for _, row in sorted(rows.items()))
    with (out / "fresh_by_function.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", "seed", "operation", "correct", "total"])
        for (arm, seed), row in sorted(rows.items()):
            for op, count in row["by_function"].items():
                writer.writerow([arm, seed, op, count, 256])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--author-dir", type=Path, default=DEFAULT_REF)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    banks, ids, groups = read_banks()
    sizes = {k: len(v[0]) for k, v in banks.items()}
    out = args.run / "evaluation"
    out.mkdir(exist_ok=True)
    predictions = out / "predictions"
    predictions.mkdir(exist_ok=True)
    rows = {}
    while True:
        added = False
        for arm in ("author", *CELLS):
            folder = args.author_dir if arm == "author" else args.run / arm
            for seed in SEEDS:
                key = (arm, seed)
                if key in rows or not (folder / f"seed-{seed}.json").exists():
                    continue
                rows[key] = score(arm, seed, folder, banks, ids, groups, predictions)
                print(arm, seed, rows[key]["primary"], rows[key]["fresh"], flush=True)
                added = True
        if added or not (out / "report.json").exists():
            result = analyse(rows, sizes)
            result.update(completed_checkpoints=len(rows), factors=FACTORS, seeds=SEEDS,
                          per_seed_denominators=sizes, fresh_bank_sha256=digest(FROZEN / "fresh.npz"),
                          original_bank_sha256=digest(PILOT / "data.npz"),
                          report_source_sha256=digest(Path(__file__)))
            export(out, rows, result)
        if not args.follow or len(rows) == (len(CELLS) + 1) * len(SEEDS):
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
