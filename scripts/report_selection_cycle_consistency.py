"""Audit endpoints and quantify candidate/goal agreement without updating models."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.cycle_experiment import fresh_models
from experiments.object_selection.data import digest, load
from experiments.object_selection.run import ROOT, producer
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, seed_for, write_json

MODES = ["baseline", "expected", "correct"]


def read(p):
    return json.loads(Path(p).read_text())


def verify_fresh_initials(config, initial_identity):
    """Reconstruct this run's declared architecture rather than a historical shape."""
    p, c = fresh_models(config, "cpu")
    expected = (module_hash(p), module_hash(c), seed_for("task-order", config["seed"]))
    if initial_identity != expected:
        raise ValueError(
            "Initial model hashes or sampler seed differ from the declared fresh recipe"
        )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_num_threads(1)
    root = args.root
    out = root / "comparison"
    out.mkdir(exist_ok=False)
    request = read(root / "request.json")
    config = request["config"]
    modes = [m for m in MODES if m in request["modes"]]
    total_updates = config["joint_updates"]
    additional_updates = config.get("additional_updates", total_updates)
    inherited_updates = total_updates - additional_updates
    assert all(digest(ROOT / k) == v for k, v in request["sources"].items())
    assert digest(args.dataset / "complete.json") == request["dataset_complete_sha256"]
    data = load(args.dataset, final=True)
    manifest = read(args.dataset / "manifest.json")
    summaries = {}
    initials = []
    ood_trials = {}
    totals = {"updates": 0, "record_visits": 0, "training_seconds": 0.0, "supported_flops": 0}
    for mode in modes:
        parent = root / mode
        assert read(parent / "status.json")["stage"] == "complete"
        initial = read(parent / "initial-verification.json")
        initials.append(
            (
                initial["producer_hash"],
                initial["consumer_hash"],
                initial["order_seed"],
                initial["diagnostic_record_ids"],
            )
        )
        ck = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)
        rec = torch.load(parent / "recovery.pt", map_location="cpu", weights_only=False)
        assert ck["training"]["selected_update"] == rec["total_update"] == total_updates
        assert rec["additional_update"] == additional_updates
        assert all(int(s["step"]) == total_updates for s in rec["optimiser"]["state"].values())
        final_lr = config["learning_rate"] * config["lr_schedule"]["final_ratio"]
        assert abs(rec["optimiser"]["param_groups"][0]["lr"] - final_lr) < 1e-12
        for part in ["producer", "consumer"]:
            assert all(
                torch.equal(v, rec[part][k]) and torch.isfinite(v).all()
                for k, v in ck[part].items()
            )
        assert all(
            digest(parent / "sources" / k) == v == digest(ROOT / k)
            for k, v in ck["binding"]["sources"].items()
        )
        p = producer("learned", ck["config"], ck["config"]["seed"], args.device)
        p.load_state_dict(ck["producer"])
        p.eval()
        assert module_hash(p) == ck["producer_hash"]
        summary = read(root / "code-analysis" / mode / "summary.json")
        training = read(parent / "training.json")
        usage = read(parent / "training-code-usage.json")
        assert [r["total_update"] for r in usage] == list(
            range(inherited_updates, total_updates + 1, config["diagnostic_interval"])
        )
        assert all(r["gradient_diagnostic"]["all_gradients_finite"] for r in usage)
        result = {
            "checkpoint_sha256": digest(parent / "checkpoint.pt"),
            "training": training,
            "splits": {},
            "goal_code_descriptions": {
                s: {
                    k: v
                    for k, v in summary["descriptions"][s].items()
                    if k not in ["categories", "modal_pairs", "slot_factor_associations"]
                }
                for s in [
                    "val_id",
                    "test_ood",
                    summary.get("combined_description_key", "balanced_all64"),
                ]
            },
            "factor_probes": summary["fit_only_probes"],
            "last_gradient_diagnostic": usage[-1]["gradient_diagnostic"],
        }
        for split in ["val_id", "test_ood"]:
            records = data[split]
            where = parent if split == "val_id" else root / "resident-ood" / mode
            arr = np.load(where / ("validation-trials.npz" if split == "val_id" else "trials.npz"))
            ids = read(
                where / ("validation-records.json" if split == "val_id" else "record-ids.json")
            )
            assert ids == list(records.record_ids) == [r["id"] for r in manifest["splits"][split]]
            targets = np.array([r["target"] for r in records.rows])
            assert np.array_equal(targets, arr["target"])
            for control in ["identity", "no_code"]:
                assert np.array_equal(
                    arr[f"{control}_correct"], arr[f"{control}_predicted"] == targets
                )
            goals = np.load(root / "code-analysis" / mode / f"{split}-codes.npz")
            goalmap = dict(zip(goals["image_ids"].tolist(), goals["codes"]))
            candidate_ids = sorted({i for row in records.rows for i in row["candidates"]})
            # Encode only declared candidate images; no test-ID inference.
            codes = []
            bank = np.load(args.dataset / "images.npy", mmap_mode="r")
            with torch.inference_mode():
                for start in range(0, len(candidate_ids), 128):
                    ix = candidate_ids[start : start + 128]
                    images = torch.as_tensor(
                        np.array(bank[ix]).transpose(0, 3, 1, 2), device=args.device
                    )
                    codes.append(p(images).validate(hard=True).ids.cpu().numpy())
            codes = np.concatenate(codes)
            candidate_map = dict(zip(candidate_ids, codes))
            all_candidates = np.array(
                [[candidate_map[i] for i in row["candidates"]] for row in records.rows]
            )
            goal = np.array([goalmap[row["goal"]] for row in records.rows])
            target_code = all_candidates[np.arange(len(records)), targets]
            selected_code = all_candidates[np.arange(len(records)), arr["identity_predicted"]]
            exact = (all_candidates == goal[:, None]).all(-1)
            wrong = exact.copy()
            wrong[np.arange(len(records)), targets] = False
            metrics = {
                "records": len(records),
                "correct": int(arr["identity_correct"].sum()),
                "accuracy": float(arr["identity_correct"].mean()),
                "no_code_accuracy": float(arr["no_code_correct"].mean()),
                "target_token_agreement": float((target_code == goal).mean()),
                "target_full_code_agreement": float((target_code == goal).all(-1).mean()),
                "selected_full_code_agreement": float((selected_code == goal).all(-1).mean()),
                "any_distractor_full_code_collision": float(wrong.any(-1).mean()),
            }
            result["splits"][split] = metrics
            np.savez_compressed(
                out / f"{mode}-{split}-candidate-codes.npz",
                candidate_image_ids=candidate_ids,
                candidate_codes=codes,
                goal_codes=goal,
                target_codes=target_code,
                selected_codes=selected_code,
                record_ids=ids,
            )
            if split == "test_ood":
                assert np.array_equal(arr["channel_values"].argmax(-1), goal)
                ood_trials[mode] = arr["identity_correct"].astype(float)
        assert module_hash(p) == ck["producer_hash"]
        del p
        cost = training["costs"]
        totals["updates"] += cost["updates"]
        totals["record_visits"] += cost["examples_seen"]
        totals["training_seconds"] += cost["elapsed_seconds"]
        totals["supported_flops"] += cost["flops"]
        summaries[mode] = result
    assert all(x == initials[0] for x in initials)
    if inherited_updates:
        parent = torch.load(
            config["predecessor_checkpoint"], map_location="cpu", weights_only=False
        )
        assert digest(config["predecessor_checkpoint"]) == config["predecessor_sha256"]
        assert (parent["producer_hash"], parent["consumer_hash"]) == initials[0][:2]
        assert all(
            read(root / mode / "initial-verification.json")["inherited_adam_age"]
            == inherited_updates
            for mode in modes
        )
    else:
        verify_fresh_initials(config, initials[0][:3])
    tasks = np.array(data["test_ood"].task_ids)
    names = sorted(set(tasks))
    rng = np.random.default_rng(231027)
    draws = rng.integers(len(names), size=(5000, len(names)))
    differences = {}
    for mode in [m for m in modes if m != "baseline" and "baseline" in modes]:
        delta = ood_trials[mode] - ood_trials["baseline"]
        groups = np.array([delta[tasks == t].mean() for t in names])
        samples = groups[draws].mean(1)
        differences[mode] = {
            "mean_percentage_points": 100 * float(delta.mean()),
            "category_bootstrap_95_percentile_pp": (
                100 * np.quantile(samples, [0.025, 0.975])
            ).tolist(),
            "scope": f"{len(names)} observed OOD categories resampled; one training seed, not training-seed uncertainty",
        }
    output = {
        "seed": config["seed"],
        "runs": summaries,
        "paired_ood_difference_vs_baseline": differences,
        "costs": totals,
        "historical_16x8_ood_accuracy": None if manifest.get("ontology") else 948 / 1024,
        "baseline_available": "baseline" in modes,
        "same_initial_models_and_sampler": True,
        "test_id_evaluated": False,
        "selection": config["selection"],
        "inherited_updates_per_branch": inherited_updates,
        "additional_updates_per_branch": additional_updates,
        "inherited_training_costs_shared_parent": parent["training"]["costs"]
        if inherited_updates
        else None,
        "weights_updated_during_report": False,
    }
    write_json(out / "summary.json", output)
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(modes))
    labels = [
        {
            "baseline": "Task only",
            "expected": (
                "Delayed cycle + contrastive"
                if config.get("cycle_schedule") == "delayed_constant"
                else "Ramped cycle + contrastive"
                if config.get("cycle_schedule") == "contrastive_linear_ramp"
                else "Cycle + contrastive"
            )
            if config.get("cycle_objective") == "contrastive"
            else "Expected cycle",
            "correct": "Correct-target cycle",
        }[m]
        for m in modes
    ]
    rows = []
    for i, mode in enumerate(modes):
        r = summaries[mode]
        rows.append(
            {
                "condition": mode,
                "id_accuracy": r["splits"]["val_id"]["accuracy"],
                "ood_accuracy": r["splits"]["test_ood"]["accuracy"],
                "ood_goal_modal_agreement": r["goal_code_descriptions"]["test_ood"][
                    "category_modal_agreement"
                ],
                "ood_target_token_agreement": r["splits"]["test_ood"]["target_token_agreement"],
            }
        )
    for offset, key, label in [(-0.18, "id_accuracy", "ID"), (0.18, "ood_accuracy", "OOD")]:
        axes[0].bar(x + offset, [100 * r[key] for r in rows], 0.36, label=label)
    for offset, key, label in [
        (-0.18, "ood_goal_modal_agreement", "Goal-view modal agreement"),
        (0.18, "ood_target_token_agreement", "Goal / correct candidate tokens"),
    ]:
        axes[1].bar(x + offset, [100 * r[key] for r in rows], 0.36, label=label)
    for ax in axes:
        ax.set_xticks(x, labels, rotation=12)
        ax.set_ylim(0, 105)
        ax.set_ylabel("%")
        ax.legend(fontsize=8)
    axes[0].set_title("Joint-decoder selection")
    axes[1].set_title("OOD code consistency")
    fig.tight_layout()
    save_figure(
        fig,
        out / "comparison.pdf",
        title=f"Cycle consistency: seed{config['seed']}, {additional_updates} new updates, {total_updates} total",
        data=rows,
        close=False,
    )
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
    assert all(digest(ROOT / k) == v for k, v in request["sources"].items())
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "same_initial_models_and_order": True,
            "full_trials_and_recoveries_checked": True,
            "all_gradients_finite": True,
            "source_corpus_verified": True,
            "comparison_sha256": digest(out / "summary.json"),
        },
    )
    print(json.dumps({"rows": rows, "ood_differences": differences, "costs": totals}, indent=2))


if __name__ == "__main__":
    main()
