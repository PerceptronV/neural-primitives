"""Frozen ID-development failure audit; labels describe errors, never condition the policy."""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.object_selection.data import digest, load
from experiments.object_selection.model import SelectionConsumer, SelectionProducer
from experiments.object_selection.run import ROOT
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.data.manipulation.categories import SHAPES
from language_regularisation.training.core import concatenate_records

FACTORS = ("colour", "size", "shape")
NAMES = (("red", "blue", "yellow", "green"), ("35 mm", "45 mm", "55 mm", "65 mm"), SHAPES)


def code_number(ids):
    return (ids * ids.new_tensor([16, 4, 1])).sum(-1)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    before = digest(args.checkpoint)
    if saved["condition"] != "learned" or saved["config"].get("estimator", "softmax") != "softmax":
        raise ValueError("This audit requires the learned softmax checkpoint")
    for relative, expected in saved["binding"]["sources"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Bound source changed: {relative}")
    if digest(args.dataset / "complete.json") != saved["binding"]["dataset_complete_sha256"]:
        raise ValueError("Dataset differs from checkpoint binding")
    if (saved["config"]["slots"], saved["config"]["alphabet"]) != (3, 4):
        raise ValueError("This exhaustive audit requires three slots and four symbols")
    data = load(args.dataset, args.device, final=False)
    assert set(data) == {"train_fit", "train_outer_query", "val_id"}
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    image_factors = np.asarray([r["category"] for r in manifest["images"]])
    cfg = saved["config"]
    p = (
        SelectionProducer(
            slots=cfg["slots"],
            alphabet=cfg["alphabet"],
            score_normalisation=cfg.get("score_normalisation"),
            score_scale=cfg.get("score_scale", 1.0),
        )
        .to(args.device)
        .eval()
    )
    c = SelectionConsumer(slots=cfg["slots"], alphabet=cfg["alphabet"]).to(args.device).eval()
    p.load_state_dict(saved["producer"])
    c.load_state_dict(saved["consumer"])
    assert module_hash(p) == saved["producer_hash"] and module_hash(c) == saved["consumer_hash"]
    shutil.copy2(__file__, args.output / Path(__file__).name)
    write_json(
        args.output / "request.json",
        {
            "checkpoint_sha256": before,
            "script_sha256": digest(Path(__file__)),
            "checkpoint": str(args.checkpoint.resolve()),
            "partitions": list(data),
            "counterfactual_use": "enumerate all codes independently of labels; compare predictions afterwards",
            "final_tests_evaluated": False,
            "weights_updated": False,
        },
    )
    pool = concatenate_records(data["train_fit"], data["train_outer_query"], partition="train_fit")
    allowed_ids = sorted(
        {
            i
            for records in data.values()
            for r in records.rows
            for i in [r["goal"], *r["candidates"]]
        }
    )
    captured = {}
    hook = p.score_transform.register_forward_hook(
        lambda module, inputs, output: captured.update(scores=output)
    )
    encoded = {}
    score_arrays = {}
    with torch.no_grad():
        bank = data["train_fit"].bank
        for start in range(0, len(allowed_ids), 128):
            ids = allowed_ids[start : start + 128]
            logits = p.score_transform(p.head(p.vision(bank[ids])).reshape(-1, 3, 4))
            numbers = code_number(logits.argmax(-1)).cpu().tolist()
            for i, number, score in zip(ids, numbers, logits.cpu().numpy()):
                encoded[i] = number
                score_arrays[i] = score
        fit_goals = sorted({r["goal"] for r in data["train_fit"].rows})
        fit_codes = sorted({encoded[i] for i in fit_goals})
        category_counts = {}
        for i in fit_goals:
            category_counts.setdefault(tuple(image_factors[i]), Counter())[encoded[i]] += 1
        category_modes = {
            k: min(v, key=lambda code: (-v[code], code)) for k, v in category_counts.items()
        }
        write_json(
            args.output / "training-category-code-counts.json",
            [
                {"factors": list(map(int, k)), "modal_code": category_modes[k], "counts": dict(v)}
                for k, v in sorted(category_counts.items())
            ],
        )
        all_ids = torch.tensor(list(itertools.product(range(4), repeat=3)), device=args.device)
        all_onehots = F.one_hot(all_ids, 4).float()
        all_goals = c.goal(all_onehots.flatten(1))
        evaluations = {}
        all_code_logits = []
        for split, records in (("training_pool", pool), ("val_id", data["val_id"])):
            raw_rows = (
                data["train_fit"].rows + data["train_outer_query"].rows
                if split == "training_pool"
                else records.rows
            )
            rows = []
            for start in range(0, len(records), 128):
                batch = records.batch(slice(start, start + 128), args.device)
                z = p(batch["goal"]).validate(hard=True)
                actual_scores = captured["scores"].reshape(-1, 3, 4).cpu().numpy()
                actual_codes = code_number(z.ids).cpu().tolist()
                candidate_code_batch = (
                    code_number(p(batch["candidates"].flatten(0, 1)).ids)
                    .reshape(-1, 4)
                    .cpu()
                    .tolist()
                )
                logits = c(batch["candidates"], z)
                probs = logits.softmax(-1).cpu().numpy()
                logits_np = logits.cpu().numpy()
                predictions = logits.argmax(-1).cpu().tolist()
                if split == "val_id":
                    b = len(predictions)
                    visual = c.vision(batch["candidates"].flatten(0, 1)).reshape(b, 4, 64)
                    v = visual[:, None].expand(-1, 64, -1, -1)
                    g = all_goals[None, :, None].expand(b, -1, 4, -1)
                    exhaustive = c.score(torch.cat((v, g, v * g), -1)).squeeze(-1)
                    original = exhaustive[torch.arange(b, device=args.device), code_number(z.ids)]
                    assert torch.allclose(original, logits, atol=1e-5, rtol=1e-5)
                    all_code_logits.append(exhaustive.cpu().numpy())
                for j, pred in enumerate(predictions):
                    r = raw_rows[start + j]
                    target = r["target"]
                    factors = np.asarray(r["factors"])
                    candidates = image_factors[r["candidates"]]
                    different = candidates != factors
                    assert np.array_equal(
                        different.sum(-1), [0 if k == target else 1 for k in range(4)]
                    )
                    candidate_codes = candidate_code_batch[j]
                    goal_code = actual_codes[j]
                    assert torch.equal(batch["goal"][j], bank[r["goal"]])
                    collisions = [k != target and candidate_codes[k] == goal_code for k in range(4)]
                    modal_collisions = [
                        k != target
                        and category_modes[tuple(candidates[k])] == category_modes[tuple(factors)]
                        for k in range(4)
                    ]
                    score = actual_scores[j]
                    margin = np.sort(score, axis=-1)[:, -1] - np.sort(score, axis=-1)[:, -2]
                    row = {
                        "id": r["id"],
                        "goal_image": r["goal"],
                        "candidate_images": r["candidates"],
                        "factors": factors.tolist(),
                        "candidate_factors": candidates.tolist(),
                        "target": target,
                        "predicted": pred,
                        "correct": pred == target,
                        "wrong_factor": None
                        if pred == target
                        else FACTORS[int(different[pred].argmax())],
                        "goal_code": goal_code,
                        "cached_code_differs": encoded[r["goal"]] != goal_code,
                        "cached_score_max_difference": float(
                            np.abs(score - score_arrays[r["goal"]]).max()
                        ),
                        "candidate_codes": candidate_codes,
                        "target_code_agrees": candidate_codes[target] == goal_code,
                        "any_distractor_code_collision": any(collisions),
                        "predicted_distractor_code_collision": bool(collisions[pred]),
                        "modal_category_collision": any(modal_collisions),
                        "target_probability": float(probs[j, target]),
                        "predicted_probability": float(probs[j, pred]),
                        "minimum_slot_margin": float(margin.min()),
                        "factor_pair_wins": {},
                    }
                    for axis, name in enumerate(FACTORS):
                        negative = int(np.flatnonzero(different[:, axis])[0])
                        row["factor_pair_wins"][name] = bool(
                            logits_np[j, target] > logits_np[j, negative]
                        )
                    rows.append(row)
            evaluations[split] = rows
            write_json(args.output / f"{split}-records.json", rows)
        val = evaluations["val_id"]
        counterfactual = np.concatenate(all_code_logits)
        reference = np.load(args.checkpoint.parent / "validation-trials.npz")
        assert np.array_equal(reference["identity_predicted"], [r["predicted"] for r in val])
        assert [r["id"] for r in val] == json.loads(
            (args.checkpoint.parent / "validation-records.json").read_text()
        )
        prediction_grid = counterfactual.argmax(-1)
        target = np.asarray([r["target"] for r in val])
        np.savez_compressed(
            args.output / "all-code-counterfactuals.npz", logits=counterfactual, target=target
        )
        for i, r in enumerate(val):
            r["any_code_selects_target"] = bool((prediction_grid[i] == target[i]).any())
            r["any_training_code_selects_target"] = bool(
                (prediction_grid[i, fit_codes] == target[i]).any()
            )
        write_json(args.output / "val_id-records.json", val)
        by_factor = []
        for axis, name in enumerate(FACTORS):
            errors = [r for r in val if r["wrong_factor"] == name]
            confusion = np.zeros((4, 4), dtype=int)
            for r in errors:
                confusion[r["factors"][axis], r["candidate_factors"][r["predicted"]][axis]] += 1
            by_factor.append(
                {
                    "factor": name,
                    "errors": len(errors),
                    "fraction_of_errors": len(errors) / sum(not r["correct"] for r in val),
                    "pairwise_target_win_rate": float(
                        np.mean([r["factor_pair_wins"][name] for r in val])
                    ),
                    "wrong_pick_confusion": confusion.tolist(),
                }
            )
        strata = []
        for axis, name in enumerate(FACTORS):
            for level, label in enumerate(NAMES[axis]):
                group = [r for r in val if r["factors"][axis] == level]
                strata.append(
                    {
                        "factor": name,
                        "level": label,
                        "records": len(group),
                        "correct": sum(r["correct"] for r in group),
                        "accuracy": float(np.mean([r["correct"] for r in group])),
                    }
                )
        categories = []
        for category in sorted(category_modes):
            group = [r for r in val if tuple(r["factors"]) == category]
            categories.append(
                {
                    "factors": list(map(int, category)),
                    "records": len(group),
                    "correct": sum(r["correct"] for r in group),
                    "errors_by_factor": dict(
                        Counter(r["wrong_factor"] for r in group if not r["correct"])
                    ),
                }
            )
        conditionals = []
        for collision in (False, True):
            for agreement in (False, True):
                group = [
                    r
                    for r in val
                    if r["any_distractor_code_collision"] == collision
                    and r["target_code_agrees"] == agreement
                ]
                conditionals.append(
                    {
                        "any_collision": collision,
                        "target_agreement": agreement,
                        "records": len(group),
                        "correct": sum(r["correct"] for r in group),
                    }
                )
        summary = {
            "partitions": {},
            "errors_by_factor": by_factor,
            "factor_strata": strata,
            "worst_categories": sorted(categories, key=lambda r: (r["correct"], r["factors"])),
            "collision_agreement_strata": conditionals,
            "counterfactual": {
                "scope": "target-informed diagnostic coverage after enumerating fixed codes; not achievable policy accuracy or a category-consistent language",
                "any_code_selects_target": sum(r["any_code_selects_target"] for r in val),
                "any_training_code_selects_target": sum(
                    r["any_training_code_selects_target"] for r in val
                ),
                "failed_records_recoverable_by_any_training_code": sum(
                    not r["correct"] and r["any_training_code_selects_target"] for r in val
                ),
            },
            "checkpoint_sha256": before,
            "weights_updated": False,
            "final_tests_evaluated": False,
        }
        for split, rows in evaluations.items():
            wrong = [r for r in rows if not r["correct"]]
            summary["partitions"][split] = {
                "records": len(rows),
                "cached_code_differences": sum(r["cached_code_differs"] for r in rows),
                "cached_score_max_difference": max(r["cached_score_max_difference"] for r in rows),
                "correct": sum(r["correct"] for r in rows),
                "accuracy": float(np.mean([r["correct"] for r in rows])),
                "goal_target_code_agreement": float(
                    np.mean([r["target_code_agrees"] for r in rows])
                ),
                "any_distractor_code_collision": float(
                    np.mean([r["any_distractor_code_collision"] for r in rows])
                ),
                "errors_with_distractor_collision": sum(
                    r["any_distractor_code_collision"] for r in wrong
                ),
                "errors_with_target_code_disagreement": sum(
                    not r["target_code_agrees"] for r in wrong
                ),
                "errors_picking_same_code_distractor": sum(
                    r["predicted_distractor_code_collision"] for r in wrong
                ),
                "high_confidence_errors_over_09": sum(
                    r["predicted_probability"] > 0.9 for r in wrong
                ),
                "errors_with_minimum_slot_margin_under_1": sum(
                    r["minimum_slot_margin"] < 1 for r in wrong
                ),
            }
        hook.remove()
        assert digest(args.checkpoint) == before
        assert module_hash(p) == saved["producer_hash"] and module_hash(c) == saved["consumer_hash"]
        write_json(args.output / "summary.json", summary)
        plt = use_headless()
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        axes[0].bar([r["factor"] for r in by_factor], [r["errors"] for r in by_factor])
        axes[0].set_ylabel("Incorrect selections")
        axes[1].bar([r["level"] for r in strata], [100 * r["accuracy"] for r in strata])
        axes[1].tick_params(axis="x", rotation=70)
        axes[1].set_ylim(0, 100)
        axes[1].set_ylabel("ID accuracy (%)")
        fig.tight_layout()
        plot_rows = [
            {"kind": "error", "label": r["factor"], "records": len(val), "value": r["errors"]}
            for r in by_factor
        ]
        plot_rows += [
            {
                "kind": "stratum_accuracy_percent",
                "label": r["level"],
                "records": r["records"],
                "value": 100 * r["accuracy"],
            }
            for r in strata
        ]
        save_figure(
            fig,
            args.output / "failure-factors.pdf",
            title="Frozen softmax checkpoint: ID-development failures",
            data=plot_rows,
            close=True,
        )
        examples = []
        for factor in FACTORS:
            examples += [r for r in val if r["wrong_factor"] == factor][:2]
        fig, axes = plt.subplots(len(examples), 5, figsize=(10, 2 * len(examples)), squeeze=False)
        for row_axes, r in zip(axes, examples):
            for j, i in enumerate([r["goal_image"], *r["candidate_images"]]):
                row_axes[j].imshow(bank[i].permute(1, 2, 0).cpu().numpy())
                label = "Goal" if j == 0 else f"Candidate {j - 1}"
                if j - 1 == r["target"]:
                    label += " (target)"
                if j - 1 == r["predicted"]:
                    label += " (picked)"
                row_axes[j].set_title(label, fontsize=8)
                row_axes[j].axis("off")
            row_axes[0].set_ylabel(r["wrong_factor"])
        fig.tight_layout()
        save_figure(
            fig,
            args.output / "failure-examples.pdf",
            title="Retained ID failures: first two per error factor",
            data=[
                {
                    "id": r["id"],
                    "wrong_factor": r["wrong_factor"],
                    "goal_image": r["goal_image"],
                    "target": r["target"],
                    "predicted": r["predicted"],
                }
                for r in examples
            ],
        )
        fig.savefig(args.output / "failure-examples-preview.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(
            json.dumps(
                {k: v for k, v in summary.items() if k not in ("worst_categories",)}, indent=2
            )
        )


if __name__ == "__main__":
    main()
