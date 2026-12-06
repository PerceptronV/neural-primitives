"""Independent paired-training audit and hard-code drift after fixed outer updates."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.teachability import image_lookup
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, write_json
from scripts.meta_structure_frozen import distributions
from scripts.run_shape_teachability import evaluate_rows, extract_features


def read(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    out = a.output.resolve()
    spec = importlib.util.spec_from_file_location(
        "bound_meta", out / "source/scripts/meta_structure_train.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.runtime()
    cfg, _binding = m.verify(out)
    histories = {}
    requests = {}
    initials = []
    fixed = []
    for seed in cfg["outer_seeds"]:
        cal = read(out / "calibration" / str(seed) / "result.json")
        for condition in cfg["conditions"]:
            label = f"{condition}_{seed}"
            d = out / "training" / label
            assert read(d / "status.json")["stage"] == "complete"
            req = read(d / "request.json")
            rows = read(d / "training.json")
            assert req["anchor_weight"] == cal["anchor_weight"]
            assert len(rows) == cfg["outer_updates"] and [r["iteration"] for r in rows] == list(
                range(cfg["outer_updates"])
            )
            assert all(np.isfinite(r["combined_grad_norm"]) for r in rows)
            ck = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=False)
            recovery = torch.load(
                d / f"recovery-{cfg['outer_updates']}.pt", map_location="cpu", weights_only=False
            )
            assert ck["producer_hash"] == rows[-1]["producer_hash"]
            assert {int(v["step"]) for v in recovery["optimiser"]["state"].values()} == {
                cfg["outer_updates"]
            }
            assert all(torch.equal(ck["producer"][k], v) for k, v in recovery["producer"].items())
            histories[label] = rows
            requests[label] = req
            initials.append(req["initial_producer_hash"])
            fixed.append(req["fixed_resident_hash"])
        for i in range(cfg["outer_updates"]):
            records = [histories[f"{c}_{seed}"][i] for c in cfg["conditions"]]
            assert all(r["query_indices"] == records[0]["query_indices"] for r in records)
            x = histories[f"meta_{seed}"][i]["meta_record"]
            y = histories[f"anchored_meta_{seed}"][i]["meta_record"]
            assert x["learner_seeds"] == y["learner_seeds"]
            assert (
                x["consumer_updates"]
                == y["consumer_updates"]
                == cfg["inner_updates"] * cfg["meta_learners"]
            )
            for xx, yy in zip(x["curve"], y["curve"]):
                for key in ["seed", "updates", "examples_seen", "distinct_examples"]:
                    assert xx[key] == yy[key]
    assert len(set(initials)) == len(set(fixed)) == 1
    write_json(
        out / "training-verification.json",
        {
            "passed": True,
            "all_final_checkpoints_and_adam_steps_verified": True,
            "completed_training_arms": len(histories),
            "paired_query_indices_all_iterations": True,
            "paired_learner_seeds_and_sample_counts_all_iterations": True,
            "initial_producer_hash": initials[0],
            "fixed_resident_hash": fixed[0],
            "binding_sha256": digest(out / "binding.json"),
            "diagnostic_source_sha256": digest(__file__),
        },
    )
    data = load(cfg["dataset"], a.device, final=True)
    bank = data["train_fit"].bank
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    lookup = image_lookup(manifest)
    ids = sorted(
        {
            i
            for (split, role, _), vv in lookup.items()
            if split in ("val_id", "test_ood") and role == "goal"
            for i in vv
        }
    )
    eval_ids = np.array(
        [
            i
            for (split, role, _), vv in lookup.items()
            if split == "test_ood" and role == "goal"
            for i in vv
        ]
    )
    p, c, saved = m.models(cfg, a.device)
    features = extract_features(c, bank, manifest["splits"]["val_id"], a.device)
    target = np.array([r["target"] for r in manifest["splits"]["val_id"]])
    base_codes = None
    records = []
    for label in ["original", *histories]:
        ages = [0] if label == "original" else list(range(16, cfg["outer_updates"] + 1, 16))
        for age in ages:
            state = (
                saved
                if label == "original"
                else torch.load(
                    out / "training" / label / f"recovery-{age}.pt",
                    map_location="cpu",
                    weights_only=False,
                )
            )
            p.load_state_dict(state["producer"])
            expected = (
                saved["producer_hash"]
                if label == "original"
                else histories[label][age - 1]["producer_hash"]
            )
            assert module_hash(p) == expected
            codes = np.full((len(bank), 4), -1, dtype=np.int64)
            with torch.inference_mode():
                for start in range(0, len(ids), 64):
                    ii = ids[start : start + 64]
                    codes[ii] = p(bank[ii]).validate(hard=True).values.argmax(-1).cpu().numpy()
            if base_codes is None:
                base_codes = codes.copy()
            info, _, _ = distributions(manifest, codes)
            pred, nll = evaluate_rows(c, features, manifest["splits"]["val_id"], codes, a.device)
            record = {
                "condition": label,
                "outer_updates": age,
                "category_information_bits": info["category_information_bits"],
                "category_recovery_ceiling": info["category_decoding_ceiling"],
                "view_variability_bits": info["view_variability_bits"],
                "goal_code_changed": float((codes[eval_ids] != base_codes[eval_ids]).any(1).mean()),
                "slot_symbol_changed": float((codes[eval_ids] != base_codes[eval_ids]).mean()),
                "resident_id_accuracy": float((pred == target).mean()),
                "resident_id_nll": float(nll.mean()),
                "producer_hash": expected,
            }
            records.append(record)
            write_json(out / "code-drift.json", records)
    assert (
        abs(
            records[0]["resident_id_accuracy"] - cfg.get("expected_parent_resident_id", 5810 / 5824)
        )
        < 1e-10
    )
    plt = use_headless()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for label in histories:
        rr = [records[0], *[r for r in records if r["condition"] == label]]
        xs = [r["outer_updates"] for r in rr]
        for ax, key in zip(
            axes, ["goal_code_changed", "category_information_bits", "resident_id_accuracy"]
        ):
            ax.plot(
                xs,
                [r[key] * (1 if key == "category_information_bits" else 100) for r in rr],
                label=label,
            )
    for ax, ylabel in zip(
        axes,
        [
            "Goals with changed hard code (%)",
            "Category information (bits)",
            "Original interpreter ID accuracy (%)",
        ],
    ):
        ax.set_xlabel("Outer updates")
        ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "code-drift.png", dpi=180)
    save_figure(
        fig,
        out / "code-drift",
        title="Fixed-checkpoint trajectory: task anchor, retained distinctions and code drift",
        data=records,
        close=True,
    )
    write_json(
        out / "drift-verification.json",
        {
            "passed": True,
            "historical_resident_replayed": True,
            "checkpoint_hashes_verified": True,
            "test_id_evaluated": False,
            "records": len(records),
            "source_sha256": digest(__file__),
        },
    )


if __name__ == "__main__":
    main()
