"""Independent array/state audit and fixed-endpoint figures for shape teachability."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest
from experiments.object_selection.model import SelectionConsumer
from experiments.object_selection.teachability import collision_report, rewrite
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.training.acquisition import fresh_consumer
from language_regularisation.training.core import BatchSchedule


def read(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = args.output
    cfg, prepared = read(out / "config.json"), read(out / "prepared.json")
    for rel, sha in prepared["sources"].items():
        assert digest(out / "source" / rel) == sha
    for rel, sha in prepared["files"].items():
        assert digest(out / rel) == sha
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    pairs, edits = read(out / "bidirectional.json"), read(out / "edit-trials.json")
    rows = {
        "old_id": manifest["splits"]["val_id"],
        "old_ood": manifest["splits"]["test_ood"],
        "bidirectional": pairs,
    }
    labels, seeds, ages = (
        ["original", *sorted(k for k in cfg["conditions"] if k != "original")],
        cfg["consumer_seeds"],
        cfg["checkpoints"],
    )
    evidence, metrics, curves, initials, orders = {}, [], {}, {}, {}
    edit_rows = []
    aucs = {label: [] for label in labels}
    finals = {label: [] for label in labels}
    for label in labels:
        code = np.load(out / f"{label}-codes.npy")
        rules = read(out / f"{label}-edit-rules.json")
        recomputed = collision_report(pairs, code)
        assert recomputed == read(out / f"{label}-bidirectional-collisions.json")
        curves[label] = []
        for seed in seeds:
            d = out / "learners" / f"{label}-{seed}"
            summary = read(d / "summary.json")
            assert read(d / "status.json")["stage"] == "complete"
            assert summary["updates"] == cfg["updates"]
            fresh = fresh_consumer(
                lambda: SelectionConsumer("learned", 4, 4),
                seed_for("shape-teachability-consumer", seed),
            )
            assert module_hash(fresh) == summary["initial_consumer_hash"]
            initials.setdefault(seed, summary["initial_consumer_hash"])
            orders.setdefault(seed, summary["order_sha256"])
            assert initials[seed] == summary["initial_consumer_hash"]
            assert orders[seed] == summary["order_sha256"]
            curve = read(d / "curve.json")
            assert [r["updates"] for r in curve] == ages
            for r in curve:
                a = np.load(d / f"predictions-{r['updates']}.npz")
                for name, records in rows.items():
                    targets = np.array([x["target"] for x in records])
                    assert np.array_equal(a[name + "_target"], targets)
                    accuracy = float((a[name + "_predicted"] == targets).mean())
                    assert accuracy == r[name]["accuracy"]
                    assert np.isclose(a[name + "_nll"].mean(), r[name]["nll"])
                    metrics.append(
                        {
                            "condition": label,
                            "seed": seed,
                            "updates": r["updates"],
                            "examples_seen": r["examples_seen"],
                            "evaluation": name,
                            "accuracy": accuracy,
                            "nll": r[name]["nll"],
                        }
                    )
                assert r["bidirectional"]["accuracy"] <= recomputed["ceiling"] + 1e-12
                evidence[str((d / f"predictions-{r['updates']}.npz").relative_to(out))] = digest(
                    d / f"predictions-{r['updates']}.npz"
                )
            curves[label].append(curve)
            y = [r["bidirectional"]["accuracy"] for r in curve]
            x = np.array(ages) * cfg["batch_size"]
            aucs[label].append(float(np.trapezoid(y, x) / x[-1]))
            finals[label].append(y[-1])
            saved = torch.load(
                d / f"checkpoint-{cfg['updates']}.pt", map_location="cpu", weights_only=False
            )
            assert saved["updates"] == cfg["updates"]
            assert {int(v["step"]) for v in saved["optimiser"]["state"].values()} == {
                cfg["updates"]
            }
            assert saved["producer_hash"] == prepared["conditions"][label]["producer_hash"]
            fresh.load_state_dict(saved["consumer"])
            assert module_hash(fresh) == saved["consumer_hash"] == summary["final_consumer_hash"]
            a = np.load(d / "edit-predictions.npz")
            report = read(d / "edit-summary.json")
            target = np.array([r["target"] for r in edits])
            assert np.array_equal(a["target"], target)
            source = code[[r["goal"] for r in edits]]
            expected = {
                "unchanged": source,
                "target_code": code[[r["target_goal"] for r in edits]],
                "edited": np.stack(
                    [
                        rewrite(source[i : i + 1], rules[r["rule"]]["rule"])[0]
                        for i, r in enumerate(edits)
                    ]
                ),
            }
            for j in range(10):
                expected[f"random{j}"] = np.stack(
                    [
                        rewrite(source[i : i + 1], rules[r["rule"]]["random"][j])[0]
                        for i, r in enumerate(edits)
                    ]
                )
            for name, z in expected.items():
                assert np.array_equal(z, a[name + "_codes"])
                hit = a[name + "_predicted"] == target
                assert float(hit.mean()) == report[name]["accuracy"]
                factors = np.array(
                    [
                        manifest["images"][r["candidates"][int(pred)]]["category"]
                        for r, pred in zip(edits, a[name + "_predicted"])
                    ]
                )
                matched = factors == np.array([r["factors"] for r in edits])
                f = np.array([r["factor"] for r in edits])
                intended = matched[np.arange(len(edits)), f]
                matched[np.arange(len(edits)), f] = True
                preserved = matched.all(-1)
                assert np.array_equal(intended, a[name + "_intended"])
                assert np.array_equal(preserved, a[name + "_preserved"])
                assert np.array_equal(hit, intended & preserved)
                edit_rows.append(
                    {
                        "condition": label,
                        "seed": seed,
                        "edit": name,
                        "accuracy": float(hit.mean()),
                        "intended": float(intended.mean()),
                        "preserved": float(preserved.mean()),
                    }
                )
            evidence[str((d / "edit-predictions.npz").relative_to(out))] = digest(
                d / "edit-predictions.npz"
            )
    for seed in seeds:
        sampler = BatchSchedule(
            len(manifest["splits"]["train_fit"]),
            cfg["batch_size"],
            seed_for("shape-teachability-order", seed),
        )
        h = hashlib.sha256()
        for _ in range(cfg["updates"]):
            h.update(sampler.next().numpy().tobytes())
        assert h.hexdigest() == orders[seed]
    rng = np.random.default_rng(cfg["protocol_seed"])
    boot = rng.integers(0, len(seeds), size=(10000, len(seeds)))
    contrasts = {}
    for label in labels[1:]:
        contrasts[label] = {}
        for name, values in [("auc", aucs), ("final", finals)]:
            delta = np.array(values[label]) - np.array(values["original"])
            contrasts[label][name] = {
                "paired_differences": delta.tolist(),
                "mean": float(delta.mean()),
                "conditional_seed_bootstrap95": np.quantile(
                    delta[boot].mean(1), [0.025, 0.975]
                ).tolist(),
            }
    summary = {
        "aucs": aucs,
        "final_bidirectional": finals,
        "paired_contrasts": contrasts,
        "collision_ceilings": {k: prepared["conditions"][k]["collisions"] for k in labels},
        "scope": "Three paired decoder initialisations conditional on each generator endpoint; outer seeds share one historical generator seed within this campaign; exposed development images; no sealed generalisation claim",
        "total_consumer_updates": len(labels) * len(seeds) * cfg["updates"],
        "total_training_examples": len(labels) * len(seeds) * cfg["updates"] * cfg["batch_size"],
    }
    write_json(out / "summary.json", summary)
    plt = use_headless()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, name in zip(axes, rows):
        for label in labels:
            ys = np.array([[r[name]["accuracy"] for r in curve] for curve in curves[label]]) * 100
            xs = np.array(ages) * cfg["batch_size"]
            ax.plot(xs, ys.mean(0), label=label)
            ax.fill_between(
                xs, ys.mean(0) - ys.std(0, ddof=1), ys.mean(0) + ys.std(0, ddof=1), alpha=0.15
            )
        ax.set_xscale("symlog", linthresh=128)
        ax.set_xlabel("Training examples seen")
        ax.set_ylabel("Exact accuracy (%)")
        ax.set_title(name)
    axes[0].legend()
    fig.tight_layout()
    save_figure(
        fig,
        out / "acquisition",
        title="Competence-anchor study: three paired fresh interpreters; bands show seed SD",
        data=metrics,
        close=True,
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    info_data = []
    for i, label in enumerate(labels):
        values = np.array(finals[label]) * 100
        axes[0].scatter(np.full(len(values), i), values, label=label)
        ceiling = prepared["conditions"][label]["collisions"]["bidirectional"]["ceiling"] * 100
        axes[0].plot([i - 0.25, i + 0.25], [ceiling] * 2, color="black", linestyle="--")
        for seed, v in zip(seeds, values):
            info_data.append(
                {"condition": label, "seed": seed, "measure": "final_accuracy", "value": v}
            )
        info_data.append(
            {"condition": label, "seed": -1, "measure": "collision_ceiling", "value": ceiling}
        )
    axes[0].set_xticks(range(len(labels)), labels)
    axes[0].set_ylabel("Accuracy / collision ceiling (%)")
    names = ["unchanged", "edited", "random", "target_code"]
    for label in labels:
        means = []
        for name in names:
            a = [
                r["accuracy"]
                for r in edit_rows
                if r["condition"] == label
                and (r["edit"].startswith("random") if name == "random" else r["edit"] == name)
            ]
            means.append(float(np.mean(a)) * 100)
        axes[1].plot(names, means, "o-", label=label)
    axes[1].set_ylabel("Exact intended target (%)")
    axes[1].legend()
    fig.tight_layout()
    # Include all plotted underlying edit values and information values in a common CSV.
    info_data += [
        {
            "condition": r["condition"],
            "seed": r["seed"],
            "measure": "edit_" + r["edit"],
            "value": 100 * r["accuracy"],
        }
        for r in edit_rows
    ]
    save_figure(
        fig,
        out / "information-and-edits",
        title="Retained distinctions and held-out selective edits at 16384 updates",
        data=info_data,
        close=True,
    )
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "workers": len(labels) * len(seeds),
            "paired_initialisations": True,
            "paired_sampling_verified": True,
            "complete_prediction_readback": True,
            "full_adam_ages": True,
            "edit_rules_and_selectivity_reconstructed": True,
            "source_and_prepared_hashes": True,
            "files": evidence,
        },
    )


if __name__ == "__main__":
    main()
