"""Recount the encoder ablation and evaluate its checkpoints on new familiar examples."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from nli_cumulative_smoke import CumulativeModel, PILOT, UPSTREAM, write
from nli_example_encoder_ablation import CELLS, ExampleEncoder
from nli_pilot_data import LENGTH, PAIRS, SPLITS, catalogue, digest, load_release


FRESH_SEED = 2026120517
PER_FUNCTION = 256
SEEDS = (0, 1, 2)
CUMULATIVE = Path("runs/nli-cumulative-smoke-20261205-v1")
ARMS = ("stage-2", "stage-3", *CELLS)


def fresh_bank(source):
    release, _ = load_release(UPSTREAM.resolve())
    perms, witnesses, groups = catalogue(release)
    seen = {(int(fid), row.tobytes()) for split in SPLITS
            for fid, episode in zip(source[f"{split}_function_id"], source[f"{split}_x"])
            for row in episode}
    assert len(seen) == PAIRS * sum(size for _, size in SPLITS.values())
    rng = np.random.Generator(np.random.PCG64(FRESH_SEED))
    ids = rng.permutation(np.repeat(sorted(groups[1]), PER_FUNCTION)).astype(np.int32)
    digits = np.arange(LENGTH, dtype=np.uint8)
    xs = np.empty((len(ids), PAIRS, LENGTH), dtype=np.uint8)
    retries = 0
    for index, fid in enumerate(ids):
        for pair in range(PAIRS):
            while True:
                row = rng.permutation(digits)
                key = (int(fid), row.tobytes())
                if key not in seen:
                    break
                retries += 1
            xs[index, pair] = row
            seen.add(key)
    ys = np.take_along_axis(xs, perms[ids, None, :], axis=-1)
    for fid in groups[1]:
        mask = ids == fid
        assert mask.sum() == PER_FUNCTION
        expected = torch.from_numpy(xs[mask].reshape(-1, LENGTH))
        for op in witnesses[fid]:
            expected = release._apply_prim(expected, op)
        np.testing.assert_array_equal(expected.numpy().reshape(-1, PAIRS, LENGTH), ys[mask])
    return xs, ys, ids, retries


@torch.inference_mode()
def predict(model, inputs, targets):
    outputs = []
    for xs, ys in zip(inputs.split(128), targets.split(128)):
        program = model.logits(model.encode(xs[:, :-1], ys[:, :-1])).softmax(-1)
        outputs.append(model.interpret(xs[:, -1], program, None).argmax(-1))
    return torch.cat(outputs).numpy().astype(np.uint8)


def evaluate(arm, seed, folder, banks, predictions_dir, template):
    weights = folder / f"seed-{seed}.pt"
    original = json.loads((folder / f"seed-{seed}.json").read_text())
    model = CumulativeModel(int(template[-1])) if template.startswith("stage-") else ExampleEncoder(template)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    model.eval()
    predictions = {name: predict(model, x, y) for name, (x, y) in banks.items()}
    stored = np.array(original["predictions"], dtype=np.uint8)
    targets = banks["primary"][1][:, -1].numpy()
    assert stored.shape == targets.shape
    saved_exact = int((stored == targets).all(1).sum())
    assert original["seed"] == seed and original["n"] == len(targets)
    assert original["history"][-1]["update"] == 6000
    assert saved_exact == original["history"][-1]["exact"]
    result = {"arm": arm, "seed": seed, "primary_exact": saved_exact,
              "cpu_primary_exact": int((predictions["primary"] == targets).all(1).sum()),
              "cpu_changed_lists": int((predictions["primary"] != stored).any(1).sum()),
              "fresh_exact": int((predictions["fresh"] == banks["fresh"][1][:, -1].numpy()).all(1).sum()),
              "checkpoint_sha256": digest(weights)}
    np.savez_compressed(predictions_dir / f"{arm}-seed-{seed}.npz", **predictions)
    return result


def paired_effects(scores, field, denominator):
    results = {}
    for k, name in enumerate(("position_scheme", "pre_layer_norm", "relu")):
        off = [arm for arm in CELLS if arm[k] == "0"]
        on = [arm[:k] + "1" + arm[k + 1:] for arm in off]
        diffs = np.array([[scores[b, seed][field] - scores[a, seed][field] for seed in SEEDS]
                          for a, b in zip(off, on)]) * 100 / denominator
        results[name] = {"mean_pp": float(diffs.mean()),
                         "per_seed_pp": diffs.mean(0).tolist(),
                         "paired_background_means_pp": {f"{a}->{b}": float(d.mean())
                                                        for a, b, d in zip(off, on, diffs)}}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--follow", action="store_true", help="wait for still-training checkpoints")
    parser.add_argument("--control", nargs=3, action="append", metavar=("NAME", "TEMPLATE", "FOLDER"),
                        help="score a separate follow-up control using the frozen fresh bank")
    parser.add_argument("--control-report", type=Path, default=Path("controls"),
                        help="directory under evaluation for these controls")
    args = parser.parse_args()
    if args.control_report.name != str(args.control_report) or args.control_report in (Path("."), Path("..")):
        parser.error("the control report must name a subdirectory of evaluation")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    protocol = json.loads((args.run / "protocol.json").read_text())
    assert digest(PILOT / "data.npz") == protocol["data_sha256"]
    base = args.run / "evaluation"
    out = base / args.control_report if args.control else base
    out.mkdir(parents=True, exist_ok=True)
    predictions_dir = out / "predictions"
    predictions_dir.mkdir(exist_ok=True)
    with np.load(PILOT / "data.npz", allow_pickle=False) as source:
        if args.control:
            original_report = json.loads((base / "report.json").read_text())
            assert digest(base / "fresh.npz") == original_report["fresh_archive_sha256"]
            with np.load(base / "fresh.npz", allow_pickle=False) as frozen:
                fresh_x, fresh_y = frozen["x"], frozen["y"]
            retries = original_report["rejected_repeat_pairs"]
        else:
            fresh_x, fresh_y, ids, retries = fresh_bank(source)
            np.savez_compressed(base / "fresh.npz", x=fresh_x, y=fresh_y, function_id=ids)
        banks = {"primary": (source["d1_x"], source["d1_y"]), "fresh": (fresh_x, fresh_y)}
    banks = {name: tuple(torch.as_tensor(array, dtype=torch.long) for array in arrays)
             for name, arrays in banks.items()}
    report = {"primary_n": len(banks["primary"][0]), "fresh_n": len(fresh_x),
              "fresh_seed": FRESH_SEED, "new_episodes_per_function": PER_FUNCTION,
              "rejected_repeat_pairs": retries, "training_archive_sha256": protocol["data_sha256"],
              "fresh_archive_sha256": digest(base / "fresh.npz"), "scorer_sha256": digest(Path(__file__)),
              "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "device": "cpu"}}
    if args.control:
        conditions = {name: (template, Path(folder)) for name, template, folder in args.control}
        if len(conditions) != len(args.control) or any(template not in ARMS for template, _ in conditions.values()):
            parser.error("each control needs a unique name and a recognised model template")
    else:
        conditions = {arm: (arm, (CUMULATIVE if arm.startswith("stage-") else args.run) / arm) for arm in ARMS}
    report["checkpoint_directories"] = {arm: str(folder) for arm, (_, folder) in conditions.items()}
    scores = {}
    while True:
        for arm, (template, directory) in conditions.items():
            for seed in SEEDS:
                if (arm, seed) in scores or not (directory / f"seed-{seed}.json").exists():
                    continue
                row = evaluate(arm, seed, directory, banks, predictions_dir, template)
                scores[arm, seed] = row
                print(arm, seed, row["primary_exact"], row["fresh_exact"], flush=True)
        report["rows"] = list(scores.values())
        complete = len(scores) == len(conditions) * len(SEEDS)
        if complete and not args.control:
            report["effects"] = {name: paired_effects(scores, f"{name}_exact", len(banks[name][0]))
                                 for name in banks}
            matched = {}
            weight_matches = {}
            for seed in SEEDS:
                directories = [args.run / "111", CUMULATIVE / "stage-3"]
                weights = [torch.load(path / f"seed-{seed}.pt", weights_only=True, map_location="cpu")
                           for path in directories]
                weight_matches[seed] = (weights[0].keys() == weights[1].keys()
                                        and all(torch.equal(w, weights[1][key]) for key, w in weights[0].items()))
                with (np.load(predictions_dir / f"111-seed-{seed}.npz") as factor,
                      np.load(predictions_dir / f"stage-3-seed-{seed}.npz") as original):
                    matched[seed] = {name: int((factor[name] == original[name]).all(1).sum()) for name in banks}
            report["all_on_vs_original_stage3_matching_cpu_outputs"] = matched
            report["all_on_vs_original_stage3_identical_weights"] = weight_matches
        report["complete"] = complete
        write(out / "report.json", report)
        if scores:
            with (out / "accuracy.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(next(iter(scores.values())).keys()))
                writer.writeheader()
                writer.writerows(scores.values())
        if complete or not args.follow:
            break
        time.sleep(12)


if __name__ == "__main__":
    main()
