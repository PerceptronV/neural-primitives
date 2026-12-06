"""Audit fixed learned recoders against identity and random bijections, with paired fresh D."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json
from scripts.meta_structure_bijection import relabel
from scripts.meta_structure_entropy_floor import conditional_entropy_floor
from scripts.run_shape_teachability import check_binding


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    root = a.output
    out = root / "report"
    out.mkdir(exist_ok=False)
    table, contrasts, audits = [], [], []
    protocol = read(root / "protocol.json")
    for parent in [0, 1]:
        run = root / f"parent{parent}"
        cfg = read(run / "config.json")
        learned = run / "acquisition"
        prepared = check_binding(learned)
        assert read(run / "training-verification.json")["passed"]
        base = Path(cfg["baseline_acquisition"])
        random = Path(protocol["random_controls"][parent])
        check_binding(base)
        check_binding(random)
        history = read(run / "training/training.json")
        matched = read(
            Path(protocol["primary_campaigns"][parent]) / "training/meta_0/training.json"
        )
        assert len(history) == len(matched) == 128
        for r, s in zip(history, matched):
            assert r["query_indices"] == s["query_indices"]
            assert r["meta_record"]["learner_seeds"] == s["meta_record"]["learner_seeds"]
            assert (
                r["meta_record"]["consumer_updates"] == s["meta_record"]["consumer_updates"] == 128
            )
        manifest = read(Path(cfg["dataset"]) / "manifest.json")
        boards = {
            "old_id": manifest["splits"]["val_id"],
            "old_ood": manifest["splits"]["test_ood"],
            "bidirectional": read(base / "bidirectional.json"),
        }
        assignment = torch.load(
            run / "training/recovery-128.pt", map_location="cpu", weights_only=False
        )
        assert {int(v["step"]) for v in assignment["optimiser"]["state"].values()} == {128}
        _, expected_mapping = linear_sum_assignment(-assignment["assignment"].double().numpy())
        assert np.array_equal(expected_mapping, assignment["mapping"].numpy())
        assert expected_mapping.tolist() == read(run / "permutation.json")["mapping"]
        old_codes = np.load(base / "original-codes.npy")
        new_codes = np.load(learned / "original_learned-codes.npy")
        assert np.array_equal(relabel(old_codes, expected_mapping), new_codes)
        for split, rows in boards.items():
            assert conditional_entropy_floor(rows, old_codes) == conditional_entropy_floor(
                rows, new_codes
            )
        for seed in cfg["assessment_seeds"]:
            initial, order = None, None
            for name, folder, preparation in [
                ("identity", base / "learners" / f"original-{seed}", base),
                ("random", random / "learners" / f"original_scrambled-{seed}", random),
                ("learned", learned / "learners" / f"original_learned-{seed}", learned),
            ]:
                assert read(folder / "status.json")["stage"] == "complete"
                summary = read(folder / "summary.json")
                initial = summary["initial_consumer_hash"] if initial is None else initial
                order = summary["order_sha256"] if order is None else order
                assert (
                    summary["initial_consumer_hash"] == initial and summary["order_sha256"] == order
                )
                assert read(folder / "request.json")["source_binding"] == digest(
                    preparation / "prepared.json"
                )
                saved = torch.load(
                    folder / f"checkpoint-{cfg['assessment_updates']}.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                assert {int(v["step"]) for v in saved["optimiser"]["state"].values()} == {
                    cfg["assessment_updates"]
                }
                curve = read(folder / "curve.json")
                assert [r["updates"] for r in curve] == cfg["assessment_ages"]
                for row in curve:
                    arrays = np.load(folder / f"predictions-{row['updates']}.npz")
                    for split, rr in boards.items():
                        target = np.array([r["target"] for r in rr])
                        assert np.array_equal(target, arrays[split + "_target"])
                        accuracy = float((target == arrays[split + "_predicted"]).mean())
                        nll = float(arrays[split + "_nll"].mean())
                        assert (
                            accuracy == row[split]["accuracy"]
                            and abs(nll - row[split]["nll"]) < 1e-10
                        )
                        table.append(
                            {
                                "parent_seed": parent,
                                "condition": name,
                                "consumer_seed": seed,
                                "evaluation": split,
                                "updates": row["updates"],
                                "examples_seen": row["examples_seen"],
                                "accuracy": accuracy,
                                "nll": nll,
                            }
                        )
        for split in boards:
            for age in [32, 16384]:
                for seed in cfg["assessment_seeds"]:
                    selected = {
                        r["condition"]: r
                        for r in table
                        if r["parent_seed"] == parent
                        and r["evaluation"] == split
                        and r["updates"] == age
                        and r["consumer_seed"] == seed
                    }
                    for control in ["identity", "random"]:
                        contrasts.append(
                            {
                                "parent_seed": parent,
                                "evaluation": split,
                                "updates": age,
                                "consumer_seed": seed,
                                "control": control,
                                "accuracy_difference": selected["learned"]["accuracy"]
                                - selected[control]["accuracy"],
                                "nll_difference": selected["learned"]["nll"]
                                - selected[control]["nll"],
                            }
                        )
        audits.append(
            {
                "parent_seed": parent,
                "method_binding": digest(run / "binding.json"),
                "training_verification": digest(run / "training-verification.json"),
                "prepared": digest(learned / "prepared.json"),
                "all_query_and_learner_schedules_match_primary_meta0": True,
                "all_finite_entropy_floors_exactly_unchanged": True,
                "effective_interface": prepared["conditions"]["original_learned"][
                    "effective_interface_sha256"
                ],
            }
        )
    plt = use_headless()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.7))
    for parent in [0, 1]:
        for col, split in enumerate(["old_id", "old_ood", "bidirectional"]):
            ax = axes[parent, col]
            for name, colour, style in [
                ("identity", "#555555", "-"),
                ("random", "#bd5b37", "--"),
                ("learned", "#367ca5", "-"),
            ]:
                rr = [
                    r
                    for r in table
                    if r["parent_seed"] == parent
                    and r["evaluation"] == split
                    and r["condition"] == name
                ]
                ages = sorted({r["updates"] for r in rr})
                ys = (
                    np.array(
                        [
                            [
                                next(
                                    r["accuracy"]
                                    for r in rr
                                    if r["updates"] == age and r["consumer_seed"] == seed
                                )
                                for age in ages
                            ]
                            for seed in [3100, 3101, 3102]
                        ]
                    )
                    * 100
                )
                xs = np.array(ages) * 16
                ax.plot(xs, ys.mean(0), style, color=colour, label=name)
                ax.fill_between(
                    xs,
                    ys.mean(0) - ys.std(0, ddof=1),
                    ys.mean(0) + ys.std(0, ddof=1),
                    color=colour,
                    alpha=0.1,
                )
            ax.axvline(512, color="black", linestyle=":", linewidth=0.7)
            ax.set_xscale("symlog", linthresh=128)
            ax.set_ylim(0, 100)
            ax.set_xlabel("Fresh-interpreter examples seen")
            ax.set_ylabel("Accuracy (%)")
            ax.set_title(f"Parent seed {parent}: {split}")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(out / "learned-bijection-acquisition.png", dpi=180)
    save_figure(
        fig,
        out / "learned-bijection-acquisition",
        title="Adaptive fixed-protocol intervention: same information, identity/random/meta-learnt geometry; final128-update maps only",
        data=table,
        close=True,
    )
    write_json(out / "paired-contrasts.json", contrasts)
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "audits": audits,
            "source_sha256": digest(__file__),
            "all_predictions_and_NLL_reconstructed": True,
            "scope": "Adaptive follow-up after observing the primary study. Two independently trained parents, one outer seed and fixed128updates; three paired fresh interpreters each. Information and collisions exactly preserved. One fixed random control permutation. All identity/stalled/negative outcomes retained; no tuning or selection.",
        },
    )


if __name__ == "__main__":
    main()
