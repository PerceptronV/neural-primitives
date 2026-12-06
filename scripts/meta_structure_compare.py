"""Compare fixed meta/anchor outcomes across two independently trained parent generators."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def read(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--parent0", type=Path, required=True)
    ap.add_argument("--parent1", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    out = a.output
    out.mkdir(exist_ok=False, parents=True)
    campaigns = [a.parent0, a.parent1]
    arms = ["original", "meta", "anchored_meta", "anchor"]
    colours = {
        "original": "#555555",
        "meta": "#bd5b37",
        "anchored_meta": "#367ca5",
        "anchor": "#4c8b75",
    }
    titles = {
        "original": "Unchanged parent",
        "meta": "Meta only",
        "anchored_meta": "Meta + task anchor",
        "anchor": "Task anchor only",
    }
    figures = []
    allrows = []
    endpointrows = []
    summaries = {}
    bindings = []
    shared_initials = {}
    shared_orders = {}
    parents = []
    parent_requests = []
    parent_initials = []
    for parent_seed, run in enumerate(campaigns):
        acq = run / "acquisition"
        cfg = read(acq / "config.json")
        edits = run / "endpoint-edits"
        beh = read(edits / "behaviour.json")
        info = read(edits / "structure.json")
        for path in [
            acq / "verification.json",
            run / "training-verification.json",
            run / "drift-verification.json",
            edits / "verification.json",
        ]:
            assert read(path)["passed"]
        parents.append(read(run / "config.json")["parent_sha256"])
        parent_path = Path(read(run / "config.json")["parent"])
        parent_request = read(parent_path.parent / "request.json")
        parent_initial = read(parent_path.parent / "initial-verification.json")
        assert parent_request["config"]["seed"] == parent_seed
        assert parent_request["config"]["joint_updates"] == 24000
        parent_requests.append(parent_request)
        parent_initials.append(parent_initial)
        binding = {
            "campaign": str(run.resolve()),
            "experiment_config": digest(run / "config.json"),
            "acquisition_config": digest(acq / "config.json"),
            "acquisition_verification": digest(acq / "verification.json"),
            "edits_verification": digest(edits / "verification.json"),
            "bidirectional": digest(acq / "bidirectional.json"),
            "edit_trials": digest(acq / "edit-trials.json"),
        }
        bindings.append(binding)
        seeds = cfg["consumer_seeds"]
        curves = {}
        grouped = {
            arm: ["original"]
            if arm == "original"
            else sorted(k for k in cfg["conditions"] if k.rsplit("_", 1)[0] == arm)
            for arm in arms
        }
        for label in cfg["conditions"]:
            curves[label] = {}
            for seed in seeds:
                d = acq / "learners" / f"{label}-{seed}"
                s = read(d / "summary.json")
                shared_initials.setdefault(seed, s["initial_consumer_hash"])
                shared_orders.setdefault(seed, s["order_sha256"])
                assert (
                    s["initial_consumer_hash"] == shared_initials[seed]
                    and s["order_sha256"] == shared_orders[seed]
                )
                curve = read(d / "curve.json")
                curves[label][seed] = curve
                for point in curve:
                    for split in ["old_id", "old_ood", "bidirectional"]:
                        allrows.append(
                            {
                                "parent_seed": parent_seed,
                                "condition": label,
                                "consumer_seed": seed,
                                "updates": point["updates"],
                                "examples_seen": point["examples_seen"],
                                "evaluation": split,
                                "accuracy": point[split]["accuracy"],
                                "nll": point[split]["nll"],
                            }
                        )
        summaries[str(parent_seed)] = {}
        for arm, labels in grouped.items():
            aggregate = {}
            for split in ["old_id", "old_ood", "bidirectional"]:
                values = np.array(
                    [
                        [[r[split]["accuracy"] for r in curves[label][seed]] for seed in seeds]
                        for label in labels
                    ]
                )
                aggregate[split] = values.mean(0)
            summaries[str(parent_seed)][arm] = {
                "labels": labels,
                "per_seed_final_bidirectional": aggregate["bidirectional"][:, -1].tolist(),
                "per_seed_at_meta_horizon_bidirectional": aggregate["bidirectional"][
                    :, cfg["checkpoints"].index(32)
                ].tolist(),
                "category_information_bits": float(
                    np.mean([info[l]["information"]["category_information_bits"] for l in labels])
                ),
            }
            for label in labels:
                for seed in seeds:
                    v = beh[label][str(seed)]
                    raw = v["symbol_lookup__0"]["accuracy"]
                    null = np.mean([v[f"symbol_lookup__{j}"]["accuracy"] for j in range(1, 11)])
                    endpointrows.append(
                        {
                            "parent_seed": parent_seed,
                            "arm": arm,
                            "condition": label,
                            "consumer_seed": seed,
                            "symbol_map_accuracy": raw,
                            "symbol_map_null": float(null),
                            "symbol_map_minus_null": float(raw - null),
                            "target_code_accuracy": v["target_code__0"]["accuracy"],
                            "category_information_bits": info[label]["information"][
                                "category_information_bits"
                            ],
                            "final_bidirectional_accuracy": curves[label][seed][-1][
                                "bidirectional"
                            ]["accuracy"],
                        }
                    )
            figures.append((parent_seed, arm, aggregate, cfg["checkpoints"], cfg["batch_size"]))
    assert len(set(parents)) == 2
    assert parent_requests[0]["sources"] == parent_requests[1]["sources"]
    for key in [
        "slots",
        "alphabet",
        "batch_size",
        "learning_rate",
        "lr_schedule",
        "score_normalisation",
        "score_scale",
        "estimator",
    ]:
        assert parent_requests[0]["config"][key] == parent_requests[1]["config"][key]
    assert len({r["producer_hash"] for r in parent_initials}) == 2
    assert len({r["consumer_hash"] for r in parent_initials}) == 2
    assert (
        len({b["bidirectional"] for b in bindings})
        == len({b["edit_trials"] for b in bindings})
        == 1
    )
    plt = use_headless()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for parent_seed, arm, aggregate, ages, batch in figures:
        for col, split in enumerate(["old_id", "old_ood", "bidirectional"]):
            ax = axes[parent_seed, col]
            ys = aggregate[split] * 100
            xs = np.array(ages) * batch
            ax.plot(xs, ys.mean(0), color=colours[arm], label=titles[arm])
            ax.fill_between(
                xs,
                ys.mean(0) - ys.std(0, ddof=1),
                ys.mean(0) + ys.std(0, ddof=1),
                alpha=0.12,
                color=colours[arm],
            )
            ax.axvline(32 * batch, color="black", lw=0.7, ls=":")
            ax.set_xscale("symlog", linthresh=128)
            ax.set_ylim(0, 100)
            ax.set_xlabel("Fresh-interpreter examples seen")
            ax.set_ylabel(f"Parent seed{parent_seed}: accuracy (%)")
            ax.set_title(split)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "independent-parent-acquisition.png", dpi=180)
    save_figure(
        fig,
        out / "independent-parent-acquisition",
        title="Two independent parents; three paired fresh interpreters; outer-seed counts2/1; bands are conditional interpreter SD",
        data=allrows,
        close=True,
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    markers = ["o", "s"]
    for parent_seed in range(2):
        baseline = [
            r for r in endpointrows if r["parent_seed"] == parent_seed and r["arm"] == "original"
        ]
        base_info = baseline[0]["category_information_bits"]
        for arm in arms[1:]:
            labels = sorted(
                {
                    r["condition"]
                    for r in endpointrows
                    if r["parent_seed"] == parent_seed and r["arm"] == arm
                }
            )
            for label in labels:
                rr = [
                    r
                    for r in endpointrows
                    if r["parent_seed"] == parent_seed and r["condition"] == label
                ]
                x = rr[0]["category_information_bits"] - base_info
                for ax, key in zip(
                    axes,
                    [
                        "symbol_map_accuracy",
                        "symbol_map_minus_null",
                        "final_bidirectional_accuracy",
                    ],
                ):
                    delta = np.array([r[key] for r in rr]) - np.array([r[key] for r in baseline])
                    ax.errorbar(
                        x,
                        delta.mean() * 100,
                        yerr=delta.std(ddof=1) * 100,
                        fmt=markers[parent_seed],
                        color=colours[arm],
                        capsize=3,
                        label=f"P{parent_seed} {titles[arm]}",
                    )
    for ax, name in zip(
        axes,
        [
            "Local symbol-map transfer",
            "Local transfer minus shuffled control",
            "Final fresh-interpreter accuracy",
        ],
    ):
        ax.axhline(0, color="grey", lw=0.7)
        ax.axvline(0, color="grey", lw=0.7)
        ax.set_xlabel("Change in category information (bits)")
        ax.set_ylabel("Paired accuracy change (percentage points)")
        ax.set_title(name)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0].legend(unique.values(), unique.keys(), fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "independent-parent-tradeoffs.png", dpi=180)
    save_figure(
        fig,
        out / "independent-parent-tradeoffs",
        title="Fixed endpoints versus own parent: each point is one outer run; bars are conditional paired-interpreter SD",
        data=endpointrows,
        close=True,
    )
    write_json(
        out / "summary.json",
        {
            "parents": summaries,
            "scope": "Two independently trained parents; two outer seeds forparent0,oneforparent1. Three paired interpreter seeds; conditional uncertainty only. Exposed development imagebanks. No favourable seed/checkpoint selection.",
        },
    )
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "independent_parent_hashes": parents,
            "parents_have_distinct_fresh_initial_G_and_D": True,
            "parents_have_identical_source_and_training_recipe_except_seed": True,
            "paired_fresh_initials_across_all_conditions_and_parents": shared_initials,
            "paired_training_orders_across_all_conditions_and_parents": shared_orders,
            "same_boards_and_edit_trials": True,
            "bindings": bindings,
            "reporter_sha256": digest(__file__),
        },
    )


if __name__ == "__main__":
    main()
