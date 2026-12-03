"""Position-free symbol replacement diagnostics with ordered and bag calibration.

Both criteria are reported for every model; neither is selected by evaluation accuracy.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import load
from experiments.object_selection.teachability import image_lookup, is_ood
from experiments.visual_nli.analysis import encode_all, predict_codes
from experiments.visual_nli.model import Generator, Interpreter
from experiments.visual_nli.run import read, verify_binding
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, seed_for, write_json


def fit(manifest, codes, seed):
    lookup = image_lookup(manifest)
    candidates = [(-1, -1), *[(a, b) for a, b in product(range(16), repeat=2) if a != b]]
    result = {}
    rng = np.random.default_rng(seed)
    for factor in range(3):
        others = [i for i in range(3) if i != factor]
        for a, b in product(range(4), repeat=2):
            if a == b:
                continue
            contexts = []
            calibration = []
            for context in product(range(4), repeat=2):
                if sum(context) % 2:
                    continue
                s = [0] * 3
                s[factor] = a
                for j, v in zip(others, context):
                    s[j] = v
                t = s.copy()
                t[factor] = b
                if is_ood(s) or is_ood(t):
                    continue
                ss = codes[lookup["train_fit", "goal", tuple(s)]]
                tt = codes[lookup["train_fit", "goal", tuple(t)]]
                calibration.append((ss, tt))
                contexts.append(list(context))
            rules = {}
            for criterion in ("ordered", "bag"):
                scores = np.zeros(len(candidates))
                for ss, tt in calibration:
                    targets = Counter(map(tuple, np.sort(tt, axis=1) if criterion == "bag" else tt))
                    sources = Counter(map(tuple, ss))
                    for k, (x, y) in enumerate(candidates):
                        for s, count in sources.items():
                            q = tuple(y if v == x else v for v in s)
                            if criterion == "bag":
                                q = tuple(sorted(q))
                            scores[k] += count * targets[q] / (len(ss) * len(tt) * len(calibration))
                best = int(np.argmax(np.round(scores, 13)))
                x, y = candidates[best]
                random = (
                    [[x, int(rng.choice([v for v in range(16) if v != x]))] for _ in range(10)]
                    if x >= 0
                    else [[-1, -1]] * 10
                )
                rules[criterion] = {
                    "replace": x,
                    "with": y,
                    "calibration_score": float(scores[best]),
                    "random": random,
                }
            result[f"{factor}:{a}:{b}"] = {
                "criteria": rules,
                "calibration_contexts": contexts,
                "candidates": len(candidates),
            }
    return result


def rewrite(codes, rows, rules, criterion, rep=None):
    selected = [rules[r["rule"]]["criteria"][criterion] for r in rows]
    if rep is None:
        pairs = np.array([[r["replace"], r["with"]] for r in selected])
    else:
        pairs = np.array([r["random"][rep] for r in selected])
    return np.where(codes == pairs[:, 0, None], pairs[:, 1, None], codes)


def run(root, device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg, _ = verify_binding(root)
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    bank = load(cfg["dataset"], device, final=True)["train_fit"].bank
    rows = read(root / "edit-trials.json")
    targets = np.array([r["target"] for r in rows])
    csv = []
    allresults = {}
    for seed in cfg["seeds"]:
        for mode in cfg["modes"]:
            dest = root / "models" / f"{mode}-seed{seed}"
            saved = torch.load(dest / "checkpoint-24000.pt", map_location="cpu", weights_only=False)
            g = Generator(seed).to(device).eval()
            d = Interpreter(mode, seed).to(device).eval()
            g.load_state_dict(saved["generator"])
            d.load_state_dict(saved["interpreter"])
            codes, features = encode_all(g, d, bank, manifest)
            rules = fit(manifest, codes, seed_for("visual-nli-substitution", seed))
            source = codes[[r["goal"] for r in rows]]
            targetcode = codes[[r["target_goal"] for r in rows]]
            arrays = {"target": targets, "source_codes": source, "target_codes": targetcode}
            stats = {}
            for criterion in ("ordered", "bag"):
                proposed = rewrite(source, rows, rules, criterion)
                pred = predict_codes(d, features, rows, proposed)
                random = np.array(
                    [
                        predict_codes(
                            d, features, rows, rewrite(source, rows, rules, criterion, rep)
                        )
                        for rep in range(10)
                    ]
                )
                arrays[criterion + "_codes"] = proposed
                arrays[criterion + "_predicted"] = pred
                arrays[criterion + "_random_predicted"] = random
                stats[criterion] = {}
                for group in ("all", "id", "ood_touch"):
                    mask = np.array([group == "all" or r["group"] == group for r in rows])
                    values = {
                        "accuracy": float((pred[mask] == targets[mask]).mean()),
                        "random": float((random[:, mask] == targets[None, mask]).mean()),
                        "ordered_target_code_match": float(
                            (proposed[mask] == targetcode[mask]).all(-1).mean()
                        ),
                        "bag_target_code_match": float(
                            (np.sort(proposed[mask], axis=1) == np.sort(targetcode[mask], axis=1))
                            .all(-1)
                            .mean()
                        ),
                        "records": int(mask.sum()),
                    }
                    stats[criterion][group] = values
                    for condition in ("accuracy", "random"):
                        csv.append(
                            {
                                "mode": mode,
                                "seed": seed,
                                "criterion": criterion,
                                "group": group,
                                "condition": condition,
                                "accuracy": values[condition],
                            }
                        )
            assert (
                module_hash(g) == saved["generator_hash"]
                and module_hash(d) == saved["interpreter_hash"]
            )
            np.savez_compressed(dest / "symbol-substitutions.npz", **arrays)
            write_json(dest / "symbol-substitution-rules.json", rules)
            write_json(dest / "symbol-substitutions.json", stats)
            allresults[f"{mode}-seed{seed}"] = stats
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    colours = ["#0072B2", "#009E73", "#CC79A7", "#E69F00"]
    for ax, criterion in zip(axes, ["ordered", "bag"]):
        for j, (mode, colour) in enumerate(zip(cfg["modes"], colours)):
            for off, condition, marker in [(-0.07, "accuracy", "o"), (0.07, "random", "x")]:
                values = [
                    r["accuracy"] * 100
                    for r in csv
                    if r["mode"] == mode
                    and r["criterion"] == criterion
                    and r["group"] == "all"
                    and r["condition"] == condition
                ]
                ax.scatter(
                    np.full(3, j + off),
                    values,
                    c=colour,
                    marker=marker,
                    label=condition if j == 0 else None,
                )
        ax.set_xticks(range(len(cfg["modes"])), cfg["modes"], fontsize=8)
        ax.set_ylim(0, 103)
        ax.set_title(f"{criterion} code-match calibration")
        ax.set_ylabel("Held-out-context target selection (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        root / "symbol-substitutions",
        title="Single context-independent symbol replacement; both fit criteria, all seeds, no neural fitting",
        data=csv,
    )
    fig.savefig(root / "symbol-substitutions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_json(
        root / "symbol-substitution-summary.json",
        {
            "results": allresults,
            "training_images_and_even_ID_contexts_only": True,
            "all_odd_evaluation_contexts_retained": True,
            "both_fit_criteria_reported_for_every_model": True,
            "frozen_models": True,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    run(a.output, a.device)


if __name__ == "__main__":
    main()
