"""Frozen continuous interface: train-only directions, probes and latent arithmetic."""

import argparse
import itertools
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.run import ROOT, factory, producer, status
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json

FACTORS = ("colour", "size", "shape")
COLOURS = ("red", "blue", "yellow", "green")
PARENT = Path("runs/object-selection-20261025-stage4-continuous-h128-d16-v1/resident-seed0")
REPLICATION = Path("runs/object-selection-20261026-stage2-oracle-continuous-seeds10-v1")
DECODER = REPLICATION / "continuous/consumer-2003/decoder-step-8192.pt"
DATASET = Path("runs/object-selection-20261024-pair-cover-balanced-k7-v1/dataset")


def read(path):
    return json.loads(Path(path).read_text())


def centroids(z, factors):
    return {tuple(f): z[(factors == f).all(1)].mean(0) for f in np.unique(factors, axis=0)}


def factor_design(factors):
    return np.column_stack([np.ones(len(factors)), np.eye(4)[factors, 1:].reshape(len(factors), 9)])


def ridge_fit(x, y):
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    design = np.column_stack([(x - mean) / scale, np.ones(len(x))])
    penalty = np.eye(design.shape[1]) * 1e-3
    penalty[-1, -1] = 0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return mean, scale, weights


def ridge_predict(x, fitted):
    mean, scale, weights = fitted
    return np.column_stack([(x - mean) / scale, np.ones(len(x))]) @ weights


def change_pairs(means, factor, low, high):
    pairs = []
    for key in sorted(means):
        other = list(key)
        other[factor] = high
        other = tuple(other)
        if key[factor] == low and other in means:
            pairs.append((key, other, means[other] - means[key]))
    return pairs


def fit_directions(fit_means):
    directions = {}
    size_steps = []
    for factor in range(3):
        for low, high in itertools.combinations(range(4), 2):
            pairs = change_pairs(fit_means, factor, low, high)
            assert pairs, (factor, low, high)
            delta = np.stack([p[2] for p in pairs])
            directions[factor, low, high] = delta.mean(0)
            if factor == 1 and high == low + 1:
                size_steps.extend(delta)
    return directions, np.mean(size_steps, axis=0)


def directed_delta(directions, factor, source, target):
    if source == target:
        return np.zeros_like(next(iter(directions.values())))
    low, high = sorted([source, target])
    return directions[factor, low, high] * (1 if source < target else -1)


def cosine(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else None


def alignment_rows(fit_means, evaluation_means):
    directions, size_step = fit_directions(fit_means)
    rows = []
    for factor in range(3):
        for low, high in itertools.combinations(range(4), 2):
            for left, right, delta in change_pairs(evaluation_means, factor, low, high):
                context = tuple(left[i] for i in range(3) if i != factor)
                rows.append(
                    {
                        "factor": FACTORS[factor],
                        "low": low,
                        "high": high,
                        "left": list(map(int, left)),
                        "right": list(map(int, right)),
                        "context": list(map(int, context)),
                        "partition": "ID"
                        if left in fit_means and right in fit_means
                        else "touches_OOD",
                        "cosine": cosine(delta, directions[factor, low, high]),
                        "relative_vector_error": float(
                            np.linalg.norm(delta - directions[factor, low, high])
                            / max(np.linalg.norm(delta), 1e-12)
                        ),
                        "delta_norm": float(np.linalg.norm(delta)),
                        "shared_size_cosine": cosine(delta, size_step) if factor == 1 else None,
                        "adjacent": high == low + 1,
                    }
                )
    return rows


def bootstrap_context_mean(rows, field, seed=2601026):
    valid = [r for r in rows if r[field] is not None]
    contexts = sorted({tuple(r["context"]) for r in valid})
    values = np.array(
        [np.mean([r[field] for r in valid if tuple(r["context"]) == c]) for c in contexts]
    )
    if not len(values):
        return {"mean": None, "context_count": 0, "interval": None}
    rng = np.random.default_rng(seed)
    boots = values[rng.integers(len(values), size=(2000, len(values)))].mean(1)
    return {
        "mean": float(values.mean()),
        "context_count": len(values),
        "interval": np.quantile(boots, [0.025, 0.975]).tolist(),
    }


def factorial_decomposition(means):
    tensor = np.stack([means[k] for k in itertools.product(range(4), repeat=3)]).reshape(
        4, 4, 4, -1
    )
    grand = tensor.mean(axis=(0, 1, 2), keepdims=True)
    total_by_dim = ((tensor - grand) ** 2).sum(axis=(0, 1, 2))
    total = total_by_dim.sum()
    components, fractions, axes = {(): grand}, {}, []
    for order in range(1, 4):
        for subset in itertools.combinations(range(3), order):
            averaged = tensor.mean(
                axis=tuple(i for i in range(3) if i not in subset), keepdims=True
            )
            component = averaged.copy()
            for previous, value in components.items():
                if set(previous) < set(subset):
                    component = component - value
            components[subset] = component
            energy = (np.broadcast_to(component, tensor.shape) ** 2).sum(axis=(0, 1, 2))
            fractions["+".join(FACTORS[i] for i in subset)] = float(energy.sum() / total)
            if order == 1:
                axes.append(
                    np.divide(
                        energy, total_by_dim, out=np.zeros_like(energy), where=total_by_dim > 1e-12
                    )
                )
    assert abs(sum(fractions.values()) - 1) < 1e-8
    return fractions, np.stack(axes, axis=1)


def geometry(fit_z, fit_f, eval_z, eval_f):
    fit_means, eval_means = centroids(fit_z, fit_f), centroids(eval_z, eval_f)
    rows = alignment_rows(fit_means, eval_means)
    fractions, axes = factorial_decomposition(eval_means)
    design = factor_design(np.array(list(fit_means)))
    weights = np.linalg.lstsq(design, np.stack(list(fit_means.values())), rcond=None)[0]
    assert np.linalg.matrix_rank(design) == 10
    reconstruction = {}
    for label, subset in [
        ("ID", [k for k in eval_means if k in fit_means]),
        ("OOD", [k for k in eval_means if k not in fit_means]),
    ]:
        if not subset:
            continue
        target = np.stack([eval_means[k] for k in subset])
        prediction = factor_design(np.array(subset)) @ weights
        reconstruction[label] = {
            "categories": len(subset),
            "r2": float(
                1 - ((target - prediction) ** 2).sum() / ((target - target.mean(0)) ** 2).sum()
            ),
        }
    alignments = {}
    for factor in FACTORS:
        for partition in ["all", "ID", "touches_OOD"]:
            selected = [
                r
                for r in rows
                if r["factor"] == factor and (partition == "all" or r["partition"] == partition)
            ]
            if not selected:
                continue
            alignments[f"{factor}/{partition}"] = {
                "pairs": len(selected),
                **bootstrap_context_mean(selected, "cosine"),
            }
            if factor == "size":
                selected = [r for r in selected if r["adjacent"]]
                alignments[f"shared_size/{partition}"] = {
                    "pairs": len(selected),
                    **bootstrap_context_mean(selected, "shared_size_cosine"),
                }
    return {
        "variance_fractions": fractions,
        "axis_main_effect_fractions": axes.tolist(),
        "alignments": alignments,
        "additive_reconstruction": reconstruction,
        "alignment_rows": rows,
    }, weights


def infer_latents(p, data, output, device):
    samples = {}
    for split in ["train_fit", "val_id", "test_ood"]:
        records = data[split]
        unique = {}
        for row in records.rows:
            key = row["goal"]
            if key in unique:
                assert unique[key] == tuple(row["factors"])
            unique[key] = tuple(row["factors"])
        ids = np.array(sorted(unique))
        factors = np.array([unique[k] for k in ids])
        with torch.inference_mode():
            values = []
            for start in range(0, len(ids), 128):
                z = p(records.bank[ids[start : start + 128]].to(device)).validate()
                assert z.channel == "continuous"
                values.append(z.values.flatten(1).cpu().numpy())
        z = np.concatenate(values).astype(np.float64)
        assert z.shape == (len(ids), 16) and np.isfinite(z).all()
        samples[split] = (z, factors, ids)
        np.savez_compressed(
            output / f"{split}-latents.npz", values=z, factors=factors, image_ids=ids
        )
    assert [len(samples[s][0]) for s in samples] == [1344, 448, 64]
    return samples


def evaluate_edits(
    c, records, samples, directions, size_step, output, device, expected_correct=1020
):
    if records.partition != "test_ood":
        raise ValueError("Latent edit evaluation requires the declared OOD partition")
    fit_means = centroids(*samples["train_fit"][:2])
    ood_z, _, ood_ids = samples["test_ood"]
    mapping = dict(zip(ood_ids, ood_z))
    targets = np.array([r["target"] for r in records.rows])

    def predict(indices, values):
        result = []
        with torch.inference_mode():
            for start in range(0, len(indices), 128):
                batch = records.batch(indices[start : start + 128], device)
                z = torch.as_tensor(
                    values[start : start + 128], dtype=torch.float32, device=device
                ).reshape(-1, 4, 4)
                code = Program(
                    z, torch.ones(z.shape[:2], dtype=torch.bool, device=device), "continuous"
                ).validate()
                scores = c(batch["candidates"], code)
                assert torch.isfinite(scores).all()
                result.extend(scores.argmax(-1).cpu().tolist())
        return np.array(result)

    real = predict(list(range(len(records))), np.stack([mapping[r["goal"]] for r in records.rows]))
    if expected_correct is not None:
        assert int((real == targets).sum()) == expected_correct
    np.savez_compressed(output / "real-target-control.npz", predicted=real, target=targets)
    write_json(output / "ood-record-ids.json", list(records.record_ids))
    results = {
        "real_target": {
            "correct": int((real == targets).sum()),
            "records": len(records),
            "accuracy": float((real == targets).mean()),
        }
    }
    for factor in [0, 1]:
        indices, source_factors, source_values, edits, shared = [], [], [], [], []
        for i, row in enumerate(records.rows):
            target = tuple(row["factors"])
            for source_level in range(4):
                source = list(target)
                source[factor] = source_level
                source = tuple(source)
                if source_level == target[factor] or source not in fit_means:
                    continue
                indices.append(i)
                source_factors.append(source)
                source_values.append(fit_means[source])
                edits.append(
                    fit_means[source]
                    + directed_delta(directions, factor, source_level, target[factor])
                )
                if factor == 1:
                    shared.append(fit_means[source] + (target[factor] - source_level) * size_step)
        assert len(indices) == 2048
        arrays = {
            "record_index": np.array(indices),
            "source_factors": np.array(source_factors),
            "target": targets[indices],
        }
        conditions = {
            "unedited_source": np.stack(source_values),
            "transition_vector": np.stack(edits),
        }
        if factor == 1:
            conditions["shared_size_vector"] = np.stack(shared)
        result = {}
        for name, values in conditions.items():
            pred = predict(indices, values)
            hit = pred == targets[indices]
            arrays[name + "_values"], arrays[name + "_predicted"] = values, pred
            result[name] = {
                "correct": int(hit.sum()),
                "records": len(hit),
                "accuracy": float(hit.mean()),
            }
        np.savez_compressed(output / f"{FACTORS[factor]}-edit-trials.npz", **arrays)
        results[FACTORS[factor]] = result
    return results


def figures(output, samples, report, additive_weights):
    plt = use_headless()
    fit_z, fit_f, _ = samples["train_fit"]
    eval_z = np.concatenate([samples[s][0] for s in ["val_id", "test_ood"]])
    eval_f = np.concatenate([samples[s][1] for s in ["val_id", "test_ood"]])
    fit_means, means = centroids(fit_z, fit_f), centroids(eval_z, eval_f)
    _, size_step = fit_directions(fit_means)
    size_unit = size_step / np.linalg.norm(size_step)
    colour_effect = additive_weights[1:4]
    _, _, vh = np.linalg.svd(colour_effect, full_matrices=False)
    colour_axes = vh[:2]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    plotted = []
    for colour, shape in itertools.product(range(4), repeat=2):
        keys = [(colour, size, shape) for size in range(4)]
        projection = np.array([means[k] @ size_unit for k in keys])
        # Centre each context at its smallest size: this displays change, not absolute level.
        projection -= projection[0]
        axs[0].plot(
            [35, 45, 55, 65],
            projection,
            color=["#d62728", "#2467cc", "#b9a000", "#26934b"][colour],
            alpha=0.7,
            marker="o",
            label=COLOURS[colour] if shape == 0 else None,
        )
        for key, value in zip(keys, projection):
            plotted.append(
                {
                    "panel": "size",
                    "colour": key[0],
                    "size": key[1],
                    "shape": key[2],
                    "x": 35 + 10 * key[1],
                    "y": float(value),
                }
            )
    axs[0].set_xlabel("Object size (mm)")
    axs[0].set_ylabel(
        "Projection on train-fit size direction\n(relative to 35 mm in each colour/shape)"
    )
    axs[0].legend()
    for size, shape in itertools.product(range(4), repeat=2):
        points = np.stack([means[colour, size, shape] for colour in range(4)]) @ colour_axes.T
        points -= points.mean(0)
        axs[1].plot(
            points[[0, 1, 2, 3, 0], 0], points[[0, 1, 2, 3, 0], 1], color="grey", alpha=0.25
        )
        for colour, point in enumerate(points):
            axs[1].scatter(*point, color=["#d62728", "#2467cc", "#b9a000", "#26934b"][colour], s=22)
            plotted.append(
                {
                    "panel": "colour",
                    "colour": colour,
                    "size": size,
                    "shape": shape,
                    "x": float(point[0]),
                    "y": float(point[1]),
                }
            )
    axs[1].set_xlabel("Train-fit colour subspace direction 1")
    axs[1].set_ylabel("Train-fit colour subspace direction 2")
    axs[1].set_title(
        "Colour configurations across sizes/shapes\n(each context centred; no ordinal colour assumption)"
    )
    fig.tight_layout()
    save_figure(
        fig,
        output / "latent-directions.pdf",
        title="Frozen continuous encoder: category-mean size and colour geometry",
        data=plotted,
        close=False,
    )
    fig.savefig(output / "latent-directions.png", dpi=170)
    plt.close(fig)
    axes = np.array(report["geometry"]["axis_main_effect_fractions"])
    fig, ax = plt.subplots(figsize=(5.7, 6.4))
    im = ax.imshow(axes, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for (i, j), value in np.ndenumerate(axes):
        ax.text(
            j,
            i,
            f"{100 * value:.0f}%",
            ha="center",
            va="center",
            color="white" if value > 0.55 else "black",
            fontsize=9,
        )
    ax.set_xticks(range(3), FACTORS)
    ax.set_yticks(range(16), range(1, 17))
    ax.set_ylabel("Raw latent coordinate")
    fig.colorbar(im, ax=ax, label="Fraction of coordinate variance")
    fig.tight_layout()
    save_figure(
        fig,
        output / "coordinate-factor-variance.pdf",
        title="Balanced 64-category main effects; remaining variance is interaction",
        data=[
            {"coordinate": i + 1, "factor": FACTORS[j], "variance_fraction": float(axes[i, j])}
            for i in range(16)
            for j in range(3)
        ],
        close=False,
    )
    fig.savefig(output / "coordinate-factor-variance.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ood-trials", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--decoder", type=Path)
    args = parser.parse_args()
    if (args.parent is None) != (args.decoder is None):
        parser.error("Supply both --parent and --decoder, or neither")
    if args.parent is not None and args.ood_trials is None:
        parser.error("Explicit models require --ood-trials for independent prediction verification")
    parent_path = args.parent or PARENT
    decoder_path = args.decoder or DECODER
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    status(args.output, "verifying")
    started = time.perf_counter()
    scores = []
    best = None
    if args.parent is None:
        scores = [
            row
            for row in read(REPLICATION / "summary.json")["rows"]
            if row["condition"] == "continuous" and row["updates"] == 8192
        ]
        best = max(scores, key=lambda row: row["ood_correct"])
        assert best["consumer_seed"] == 2003 and best["ood_correct"] == 1020
        assert (
            digest(parent_path / "checkpoint.pt")
            == "57db236779571e8681ff6d933bd61ac9863e0481b95850b19db0b23f84a89bb7"
        )
    assert read(parent_path / "status.json")["stage"] == "complete"
    saved = torch.load(parent_path / "checkpoint.pt", map_location="cpu", weights_only=False)
    decoder = torch.load(decoder_path, map_location="cpu", weights_only=False)
    assert saved["condition"] == "continuous" and decoder["producer_hash"] == saved["producer_hash"]
    assert decoder["updates"] == 8192
    assert saved["config"]["slots"] == saved["config"]["alphabet"] == 4
    hashes = {
        str(parent_path / "checkpoint.pt"): digest(parent_path / "checkpoint.pt"),
        str(decoder_path): digest(decoder_path),
        str(Path(__file__).resolve()): digest(__file__),
    }
    if best is not None:
        hashes[str(REPLICATION / "summary.json")] = digest(REPLICATION / "summary.json")
    if args.ood_trials is not None:
        hashes[str(args.ood_trials)] = digest(args.ood_trials)
    for name, expected in saved["binding"]["sources"].items():
        assert digest(parent_path / "sources" / name) == expected
        # Historical training utilities may have acquired optional features since this model.
        # Executed model and data definitions must still match; report all other differences.
    changed = [
        name
        for name, expected in saved["binding"]["sources"].items()
        if digest(ROOT / name) != expected
    ]
    assert set(changed) <= {"experiments/object_selection/continue_training.py"}
    for name in saved["binding"]["sources"]:
        hashes[str(ROOT / name)] = digest(ROOT / name)
    for name in ["experiments/object_selection/model.py", "experiments/object_selection/data.py"]:
        assert digest(ROOT / name) == saved["binding"]["sources"][name]
        hashes[str(ROOT / name)] = digest(ROOT / name)
    assert digest(DATASET / "complete.json") == saved["binding"]["dataset_complete_sha256"]
    write_json(
        args.output / "request.json",
        {
            "hashes": hashes,
            "dataset_complete_sha256": digest(DATASET / "complete.json"),
            "historical_source_differences": changed,
            "scope": "Frozen 16-value encoder; fit-only probes/directions; all64 descriptive geometry; declared frozen replacement decoder edits",
            "ridge": 0.001,
            "seed": 2601026,
            "encoder_seed": saved["config"].get("seed", 0),
            "consumer_seed": decoder["consumer_seed"],
            "parent": str(parent_path),
            "decoder": str(decoder_path),
            "task_updates": 0,
            "test_id_evaluated": False,
        },
    )
    shutil.copyfile(__file__, args.output / "analysis_source.py")
    p = producer("continuous", saved["config"], 0, args.device)
    p.load_state_dict(saved["producer"])
    p.eval()
    c = factory("continuous", saved["config"])().to(args.device)
    c.load_state_dict(decoder["consumer"])
    c.eval()
    assert module_hash(p) == saved["producer_hash"] and module_hash(c) == decoder["consumer_hash"]
    for model in [p, c]:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    data = load(DATASET, final=True)
    status(args.output, "encoding")
    samples = infer_latents(p, data, args.output, args.device)
    fit_z, fit_f, _ = samples["train_fit"]
    eval_z = np.concatenate([samples[s][0] for s in ["val_id", "test_ood"]])
    eval_f = np.concatenate([samples[s][1] for s in ["val_id", "test_ood"]])
    assert len(eval_z) == 512 and set(np.unique(eval_f, axis=0, return_counts=True)[1]) == {8}
    analysis, weights = geometry(fit_z, fit_f, eval_z, eval_f)
    probe = ridge_fit(
        fit_z, np.column_stack([np.eye(4)[fit_f].reshape(len(fit_f), 12), 35 + 10 * fit_f[:, 1]])
    )
    probes = {}
    for split, (z, f, ids) in samples.items():
        pred = ridge_predict(z, probe)
        classes = pred[:, :12].reshape(-1, 3, 4).argmax(-1)
        size = 35 + 10 * f[:, 1]
        probes[split] = {
            "accuracy": dict(zip(FACTORS, (classes == f).mean(0).tolist())),
            "joint_accuracy": float((classes == f).all(1).mean()),
            "size_mae_mm": float(np.abs(pred[:, -1] - size).mean()),
            "size_r2": float(
                1 - ((pred[:, -1] - size) ** 2).sum() / ((size - size.mean()) ** 2).sum()
            ),
        }
        np.savez_compressed(
            args.output / f"{split}-probe.npz",
            image_ids=ids,
            factors=f,
            predicted=classes,
            size_prediction_mm=pred[:, -1],
        )
    np.savez_compressed(
        args.output / "fit-only-models.npz",
        probe_mean=probe[0],
        probe_scale=probe[1],
        probe_weights=probe[2],
        additive_weights=weights,
    )
    fit_means = centroids(fit_z, fit_f)
    directions, size_step = fit_directions(fit_means)
    np.savez_compressed(
        args.output / "fit-only-directions.npz",
        keys=np.array(list(directions)),
        values=np.stack(list(directions.values())),
        shared_size_step=size_step,
    )
    status(args.output, "latent_edits")
    edits = evaluate_edits(
        c,
        data["test_ood"],
        samples,
        directions,
        size_step,
        args.output,
        args.device,
        expected_correct=1020 if best else None,
    )
    if args.ood_trials is not None:
        prior = np.load(args.ood_trials)
        actual = np.load(args.output / "real-target-control.npz")
        assert np.array_equal(prior["target"], actual["target"])
        assert np.array_equal(prior["identity_predicted"], actual["predicted"])
    report = {
        "model_selection": {
            "best_decoder": best,
            "mean_ood": float(np.mean([row["ood_accuracy"] for row in scores])) if scores else None,
            "shared_producer_across_decoders": True,
            "decoder_selection": "historical OOD best"
            if best
            else "predeclared seed; no outcome selection",
        },
        "geometry": analysis,
        "fit_only_probes": probes,
        "decoder_edits": edits,
        "producer_hash": saved["producer_hash"],
        "consumer_hash": decoder["consumer_hash"],
        "weights_updated": False,
        "test_id_evaluated": False,
        "seconds": time.perf_counter() - started,
        "caveats": "One encoder per report; see model_selection for decoder rule; context bootstrap is descriptive, not across-encoder uncertainty. ID/OOD goal views are not nuisance-matched causal interventions. Colour is categorical. Raw geometry is not invariant to arbitrary affine reparameterisation.",
    }
    assert module_hash(p) == saved["producer_hash"] and module_hash(c) == decoder["consumer_hash"]
    assert all(digest(path) == sha for path, sha in hashes.items())
    assert digest(DATASET / "complete.json") == saved["binding"]["dataset_complete_sha256"]
    write_json(args.output / "summary.json", report)
    figures(args.output, samples, report, weights)
    status(args.output, "complete")
    print(
        json.dumps(
            {
                "probes": probes,
                "alignments": analysis["alignments"],
                "variance": analysis["variance_fractions"],
                "reconstruction": analysis["additive_reconstruction"],
                "edits": edits,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
