"""Audit every encoder replication and compare rotation-invariant latent geometry."""

import argparse
import itertools
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.run import ROOT, status
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import seed_for, write_json
from scripts.analyse_selection_continuous_geometry import (
    FACTORS,
    centroids,
    geometry,
    ridge_fit,
    ridge_predict,
)
from scripts.analyse_selection_continuous_geometry_controls import conditional_size_directions
from scripts.run_selection_stage2 import checkpoint_steps

REFERENCE = Path("runs/object-selection-20261026-continuous-latent-geometry-v2")
REFERENCE_CONTROLS = Path("runs/object-selection-20261026-continuous-latent-geometry-controls-v1")
COLOURS = ["red", "blue", "yellow", "green"]


def read(path):
    return json.loads(Path(path).read_text())


def extract(seed, analysis, controls):
    g = analysis["geometry"]
    row = {"encoder_seed": seed}
    for factor in ["colour", "shape", "shared_size"]:
        for partition in ["all", "touches_OOD"]:
            row[f"{factor}_{partition}_cosine"] = g["alignments"][f"{factor}/{partition}"]["mean"]
    for partition in ["all", "touches_OOD"]:
        row[f"conditional_size_{partition}_cosine"] = controls["alignment"][partition]["mean"]
    for name, value in g["variance_fractions"].items():
        row[f"variance_{name}"] = value
    row["interaction_fraction"] = sum(v for k, v in g["variance_fractions"].items() if "+" in k)
    matrix = np.asarray(controls["per_colour_size_direction_cosines"])
    for i, j in itertools.combinations(range(4), 2):
        row[f"size_cosine_{COLOURS[i]}_{COLOURS[j]}"] = float(matrix[i, j])
    for factor in ["colour", "size", "shape"]:
        row[f"ood_linear_{factor}"] = analysis["fit_only_probes"]["test_ood"]["accuracy"][factor]
    row["real_ood"] = analysis["decoder_edits"]["real_target"]["accuracy"]
    row["global_size_edit"] = analysis["decoder_edits"]["size"]["transition_vector"]["accuracy"]
    row["conditional_size_edit"] = controls["decoder_controls"]["colour_conditioned_transition"][
        "accuracy"
    ]
    row["centroid_ood"] = controls["decoder_controls"]["real_target_centroid"]["accuracy"]
    return row


def checked_trials(path, targets, prediction_key, accuracy):
    a = np.load(path)
    assert np.array_equal(a["target"], targets)
    pred = a[prediction_key]
    assert pred.shape == targets.shape and np.all((0 <= pred) & (pred < 7))
    assert float((pred == targets).mean()) == accuracy
    return a


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--wait-for-queue", action="store_true")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    root = args.root
    if args.wait_for_queue:
        while True:
            state = read(root / "status.json")
            if state["stage"] == "complete":
                break
            if state["stage"] != "replicating":
                raise RuntimeError(f"Queue stopped: {state}")
            os.kill(state["pid"], 0)
            cmdline = Path(f"/proc/{state['pid']}/cmdline").read_bytes()
            assert b"run_selection_continuous_encoder_replication.py" in cmdline
            print(f"Waiting on verified live queue PID {state['pid']}", flush=True)
            time.sleep(30)
    assert read(root / "status.json")["stage"] == "complete"
    request = read(root / "request.json")
    assert request["encoder_seeds"] == [1, 2, 3, 4, 5]
    assert request["decoder_seeds"] == [2000, 2001]
    for name, sha in request["sources"].items():
        assert digest(ROOT / name) == digest(root / "sources" / name) == sha
    dataset = Path(read(root / "encoder-1/acquisition-config.json")["dataset"])
    assert digest(dataset / "complete.json") == request["dataset_complete_sha256"]
    data = load(dataset, final=True)
    target = {s: np.array([r["target"] for r in data[s].rows]) for s in ["val_id", "test_ood"]}
    rows = [extract(0, read(REFERENCE / "summary.json"), read(REFERENCE_CONTROLS / "summary.json"))]
    historical = read(
        "runs/object-selection-20261026-stage2-oracle-continuous-seeds10-v1/summary.json"
    )
    reference_scores = {
        r["consumer_seed"]: r
        for r in historical["rows"]
        if r["condition"] == "continuous" and r["updates"] == 8192
    }
    assert set(reference_scores) == set(range(2000, 2010))
    rows[0].update(
        replacement_ood_mean=float(np.mean([r["ood_accuracy"] for r in reference_scores.values()])),
        replacement_id_mean=None,
        decoder_2000_ood=reference_scores[2000]["ood_accuracy"],
        decoder_2001_ood=reference_scores[2001]["ood_accuracy"],
    )
    initial, final, initial_decoders = [], [], []
    evidence = {}
    distances = []
    costs = {"joint_updates": 0, "decoder_updates": 0, "record_visits": 0, "worker_seconds": 0.0}
    for seed in [0, 1, 2, 3, 4, 5]:
        base = root / f"encoder-{seed}"
        analysis_dir = REFERENCE if seed == 0 else base / "geometry"
        controls_dir = REFERENCE_CONTROLS if seed == 0 else base / "geometry-controls"
        samples = {
            s: np.load(analysis_dir / f"{s}-latents.npz")
            for s in ["train_fit", "val_id", "test_ood"]
        }
        fit = samples["train_fit"]
        values = np.concatenate([samples[s]["values"] for s in ["val_id", "test_ood"]])
        factors = np.concatenate([samples[s]["factors"] for s in ["val_id", "test_ood"]])
        means = centroids(values, factors)
        m = np.stack([means[k] for k in sorted(means)])
        d = np.linalg.norm(m[:, None] - m[None, :], axis=-1)
        distances.append(d[np.triu_indices(64, 1)])
        if seed == 0:
            continue
        for directory in [
            base / "joint",
            base / "consumer-2000",
            base / "consumer-2001",
            base / "ood",
            analysis_dir,
            controls_dir,
        ]:
            assert read(directory / "status.json")["stage"] == "complete"
        parent = torch.load(base / "joint/checkpoint.pt", map_location="cpu", weights_only=False)
        assert parent["condition"] == "continuous" and parent["config"]["seed"] == seed
        assert parent["training"]["selected_update"] == parent["config"]["joint_updates"] == 24000
        assert parent["config"]["score_normalisation"] is None
        cost = parent["training"]["costs"]
        assert cost["updates"] == 24000 and cost["examples_seen"] == 24000 * 128
        costs["joint_updates"] += cost["updates"]
        costs["record_visits"] += cost["examples_seen"]
        costs["worker_seconds"] += read(base / "joint/status.json")["run_seconds_excluding_imports"]
        init = read(base / "joint/initial-verification.json")
        initial.append(init["producer_hash"])
        final.append(parent["producer_hash"])
        assert initial[-1] != final[-1]
        diagnostics = read(base / "joint/training-code-usage.json")
        assert diagnostics[-1]["additional_update"] == 24000
        assert all(r["gradient_diagnostic"]["all_gradients_finite"] for r in diagnostics)
        assert diagnostics[0]["gradient_diagnostic"]["upstream_code_gradient_l2"] > 0
        assert read(base / "joint/validation-records.json") == list(data["val_id"].record_ids)
        checked_trials(
            base / "joint/validation-trials.npz",
            target["val_id"],
            "identity_predicted",
            parent["training"]["identity"]["exact_accuracy"],
        )
        a = read(analysis_dir / "summary.json")
        controls = read(controls_dir / "summary.json")
        assert a["producer_hash"] == parent["producer_hash"] and not a["weights_updated"]
        assert not a["test_id_evaluated"] and not controls["test_id_evaluated"]
        assert read(analysis_dir / "request.json")["encoder_seed"] == seed
        assert read(analysis_dir / "request.json")["consumer_seed"] == 2000
        assert read(analysis_dir / "ood-record-ids.json") == list(data["test_ood"].record_ids)
        for split, arr in samples.items():
            expected = {r["goal"]: r["factors"] for r in data[split].rows}
            assert arr["image_ids"].tolist() == sorted(expected)
            assert np.array_equal(arr["factors"], [expected[k] for k in sorted(expected)])
            assert np.isfinite(arr["values"]).all()
        assert [len(samples[s]["values"]) for s in samples] == [1344, 448, 64]
        recomputed, _ = geometry(fit["values"], fit["factors"], values, factors)
        assert recomputed == a["geometry"]
        fitted = ridge_fit(
            fit["values"],
            np.column_stack(
                [
                    np.eye(4)[fit["factors"]].reshape(len(fit["values"]), 12),
                    35 + 10 * fit["factors"][:, 1],
                ]
            ),
        )
        for split, arr in samples.items():
            predicted = ridge_predict(arr["values"], fitted)[:, :12].reshape(-1, 3, 4).argmax(-1)
            recorded = np.load(analysis_dir / f"{split}-probe.npz")
            assert np.array_equal(predicted, recorded["predicted"])
            for i, factor in enumerate(FACTORS):
                assert (
                    float((predicted[:, i] == arr["factors"][:, i]).mean())
                    == a["fit_only_probes"][split]["accuracy"][factor]
                )
        for name, sha in read(analysis_dir / "request.json")["hashes"].items():
            assert digest(name) == sha
        assert (
            digest(analysis_dir / "summary.json")
            == read(controls_dir / "request.json")["parent_analysis_summary_sha256"]
        )
        assert (
            digest(controls_dir / "analysis_source.py")
            == read(controls_dir / "request.json")["source_sha256"]
        )
        real = checked_trials(
            analysis_dir / "real-target-control.npz",
            target["test_ood"],
            "predicted",
            a["decoder_edits"]["real_target"]["accuracy"],
        )
        prior = np.load(base / "ood/continuous/2000/trials.npz")
        assert np.array_equal(real["predicted"], prior["identity_predicted"])
        for factor in ["colour", "size"]:
            trials = np.load(analysis_dir / f"{factor}-edit-trials.npz")
            indices = trials["record_index"]
            assert len(indices) == 2048 and np.array_equal(
                np.bincount(indices, minlength=1024), np.full(1024, 2)
            )
            assert np.array_equal(trials["target"], target["test_ood"][indices])
            fit_keys = set(centroids(fit["values"], fit["factors"]))
            assert all(tuple(f) in fit_keys for f in trials["source_factors"])
            for condition, record in a["decoder_edits"][factor].items():
                assert (
                    float((trials[condition + "_predicted"] == trials["target"]).mean())
                    == record["accuracy"]
                )
        ctr = np.load(controls_dir / "control-trials.npz")
        assert np.array_equal(ctr["target"], target["test_ood"])
        assert (
            float((ctr["centroid_predicted"] == ctr["target"]).mean())
            == controls["decoder_controls"]["real_target_centroid"]["accuracy"]
        )
        for condition in ["colour_conditioned_step", "colour_conditioned_transition"]:
            assert (
                float(
                    (
                        ctr[condition + "_predicted"] == target["test_ood"][ctr["record_index"]]
                    ).mean()
                )
                == controls["decoder_controls"][condition]["accuracy"]
            )
        shared, _ = conditional_size_directions(centroids(fit["values"], fit["factors"]))
        stored = np.load(controls_dir / "fit-only-conditional-directions.npz")["shared"]
        assert np.array_equal(stored, np.stack(list(shared.values())))
        cfg = read(base / "acquisition-config.json")
        assert cfg["generator_seed"] == seed and cfg["consumer_seeds"] == [2000, 2001]
        assert digest(base / "joint/checkpoint.pt") == cfg["parent_checkpoint_sha256"]
        row = extract(seed, a, controls)
        id_scores, ood_scores = [], []
        ood = read(base / "ood/summary.json")["reports"]["continuous"]
        assert read(base / "ood/record-ids.json") == list(data["test_ood"].record_ids)
        for decoder_seed in [2000, 2001]:
            out = base / f"consumer-{decoder_seed}"
            acq = read(out / "acquisition.json")
            assert acq["producer_hash"] == parent["producer_hash"] and acq["producer_unchanged"]
            assert acq["producer_gradients_absent"]
            assert acq["costs"]["consumer_updates"] == 8192
            assert acq["costs"]["examples_seen"] == 8192 * 128
            costs["decoder_updates"] += acq["costs"]["consumer_updates"]
            costs["record_visits"] += acq["costs"]["examples_seen"]
            costs["worker_seconds"] += read(out / "status.json")["elapsed_seconds"]
            assert acq["actual_consumer_seed"] == seed_for(
                "selection-evaluation-consumer", seed, decoder_seed
            )
            initial_decoders.append(acq["initial_consumer_hash"])
            assert read(out / "evaluation-records.json") == list(data["val_id"].record_ids)
            steps, _ = checkpoint_steps(8192, cfg["acquisition_checkpoints"])
            assert [r["updates"] for r in acq["curve"]] == steps
            hashes = read(out / "snapshot-hashes.json")
            for age in steps:
                assert digest(out / f"decoder-step-{age}.pt") == hashes[str(age)]
                accuracy = next(r["exact_accuracy"] for r in acq["curve"] if r["updates"] == age)
                checked_trials(
                    out / f"step-{age}-trials.npz", target["val_id"], "predicted", accuracy
                )
            for name, sha in read(out / "request.json")["sources"].items():
                assert digest(ROOT / name) == digest(out / "sources" / name) == sha
            score = ood["decoders"][str(decoder_seed)]["identity"]["accuracy"]
            checked_trials(
                base / f"ood/continuous/{decoder_seed}/trials.npz",
                target["test_ood"],
                "identity_predicted",
                score,
            )
            id_scores.append(acq["curve"][-1]["exact_accuracy"])
            ood_scores.append(score)
            row[f"decoder_{decoder_seed}_ood"] = score
        assert row["real_ood"] == ood_scores[0]
        row.update(
            replacement_id_mean=float(np.mean(id_scores)),
            replacement_ood_mean=float(np.mean(ood_scores)),
        )
        rows.append(row)
        evidence[str(seed)] = {
            "initial_producer_hash": initial[-1],
            "final_producer_hash": final[-1],
            "parent_checkpoint_sha256": cfg["parent_checkpoint_sha256"],
        }
    assert len(set(initial)) == len(set(final)) == 5 and len(set(initial_decoders)) == 10
    reference_hash = read(REFERENCE / "summary.json")["producer_hash"]
    assert reference_hash not in final
    assert costs["joint_updates"] == 120000 and costs["decoder_updates"] == 81920
    assert costs["record_visits"] == 25845760
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.output / "report_source.py")
    metrics = [k for k in rows[1] if k != "encoder_seed"]
    aggregate = {}
    for key in metrics:
        values = np.array([r[key] for r in rows[1:]], dtype=float)
        aggregate[key] = {
            "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    report = {
        "rows": rows,
        "training_costs": costs,
        "new_seed_summary": aggregate,
        "verification": evidence,
        "distance_correlations": np.corrcoef(distances).tolist(),
        "encoder_seeds_complete": [1, 2, 3, 4, 5],
        "independent_new_encoders": 5,
        "test_id_evaluated": False,
        "reference_caveat": "Seed0 edits use historical OOD-selected decoder2003; new edits use predeclared2000. Seed0 mean uses ten decoders; new means use two.",
        "controls_metadata_correction": "The reused controls helper retains posthoc:true from seed0. Controls for seeds1-5 were declared before training in PLAN/log; they are prospective replications.",
        "scope": "Exposed development corpus; seed variability conditional on one dataset; raw Euclidean geometry; no causal disentanglement claim",
    }
    write_json(args.output / "summary.json", report)
    plots(args.output, rows)
    write_json(
        args.output / "verification.json",
        {
            "all_declared_runs_complete": True,
            "distinct_initial_and_final_encoders": True,
            "all_id_snapshots_verified": True,
            "ood_predictions_verified": True,
            "geometry_recomputed_from_saved_latents": True,
            "train_only_conditional_directions_recomputed": True,
            "source_sha256": digest(__file__),
            "root_request_sha256": digest(root / "request.json"),
        },
    )
    status(args.output, "complete")
    print(json.dumps(report, indent=2))


def plots(output, rows):
    plt = use_headless()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    pair_rows = []
    for ax, row in zip(axes.flat, rows):
        matrix = np.eye(4)
        for i, j in itertools.combinations(range(4), 2):
            matrix[i, j] = matrix[j, i] = row[f"size_cosine_{COLOURS[i]}_{COLOURS[j]}"]
        im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.65 else "black",
            )
            pair_rows.append(
                {
                    "encoder_seed": row["encoder_seed"],
                    "colour_a": COLOURS[i],
                    "colour_b": COLOURS[j],
                    "cosine": value,
                }
            )
        ax.set_xticks(range(4), COLOURS, rotation=25)
        ax.set_yticks(range(4), COLOURS)
        ax.grid(False)
        ax.set_title(
            f"Encoder {row['encoder_seed']}" + (" (historical)" if row["encoder_seed"] == 0 else "")
        )
    fig.colorbar(
        im, ax=list(axes.flat), fraction=0.02, pad=0.04, label="Cosine of train-fit size directions"
    )
    save_figure(
        fig,
        output / "size-directions-by-seed.pdf",
        title="Does the same colour-dependent size geometry recur?",
        data=pair_rows,
    )
    fig.savefig(output / "size-directions-by-seed.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    keys = [
        "colour_all_cosine",
        "shape_all_cosine",
        "shared_size_all_cosine",
        "conditional_size_all_cosine",
    ]
    for key, label in zip(
        keys, ["Colour transitions", "Shape transitions", "Global size", "Size within colour"]
    ):
        axes[0].plot([r["encoder_seed"] for r in rows], [r[key] for r in rows], "o-", label=label)
    axes[0].set_ylim(-0.1, 1.05)
    axes[0].set_ylabel("Mean direction alignment (cosine)")
    axes[0].legend(fontsize=8)
    for key, label in [
        ("interaction_fraction", "Interaction variance"),
        ("variance_colour", "Colour main effect"),
        ("variance_size", "Size main effect"),
        ("variance_shape", "Shape main effect"),
    ]:
        axes[1].plot(
            [r["encoder_seed"] for r in rows], [100 * r[key] for r in rows], "o-", label=label
        )
    axes[1].set_ylabel("Latent variance (%)")
    axes[1].legend(fontsize=8)
    for key, label in [
        ("real_ood", "Real target"),
        ("global_size_edit", "Global size edit"),
        ("conditional_size_edit", "Colour-specific size edit"),
        ("centroid_ood", "Target centroid"),
    ]:
        axes[2].plot(
            [r["encoder_seed"] for r in rows], [100 * r[key] for r in rows], "o-", label=label
        )
    axes[2].set_ylabel("OOD target selection (%)")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(range(6))
        ax.set_xlabel("Encoder seed (0 = historical reference)")
    fig.tight_layout()
    save_figure(
        fig,
        output / "geometry-across-seeds.pdf",
        title="Fixed-budget continuous encoders: direction consistency and entanglement",
        data=rows,
    )
    fig.savefig(output / "geometry-across-seeds.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
