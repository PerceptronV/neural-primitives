"""Independent saved-array and code-drift audit for the short NLI meta probe."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json
from scripts.meta_structure_nli_quick_audit import digest


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    out = args.run / "report-v2"
    out.mkdir(exist_ok=False)
    metrics = json.loads((args.run / "metrics.json").read_text())
    assert len(metrics) == 96
    hashes = {}
    for r in metrics:
        path = args.run / f"{r['condition']}-{r['seed']}-{r['updates']}.npz"
        a = np.load(path)
        assert a["predicted"].shape == a["target"].shape == a["nll"].shape == (128, 20)
        assert np.isfinite(a["nll"]).all()
        assert abs(float(a["nll"].mean(dtype=np.float64)) - r["nll"]) < 1e-12
        expected_accuracy = float((a["predicted"] == a["target"]).mean())
        assert abs(expected_accuracy - r["token_accuracy"]) <= 2 * np.spacing(expected_accuracy)
        assert float((a["predicted"] == a["target"]).all(1).mean()) == r["query_accuracy"]
        hashes.setdefault(r["seed"], set()).add(r["initial_consumer_hash"])
    assert len(hashes) == 16 and all(len(v) == 1 for v in hashes.values())
    assert len({next(iter(v)) for v in hashes.values()}) == 16
    drift = []
    table = []
    for stream in [0, 1]:
        records = json.loads((args.run / f"replay{stream}/results.json").read_text())
        baseline = {r["id"]: r for r in records if r["age"] == 0}
        for age in [0, 8, 16, 32]:
            current = [r for r in records if r["age"] == age]
            assert len(current) == 23 and all(r["records"] == 32 for r in current)
            codes = np.array([c for r in current for c in r["codes"]])
            old = np.array([c for r in current for c in baseline[r["id"]]["codes"]])
            counts = Counter(map(tuple, codes))
            row = {
                "stream": stream,
                "outer_updates": age,
                "episodes": len(codes),
                "resident_accuracy": sum(r["correct"] for r in current) / len(codes),
                "within_task_modal_agreement": sum(r["count"] for r in current) / len(codes),
                "unique_symbols": len(np.unique(codes)),
                "unique_whole_codes": len(counts),
                "changed_program_fraction": float((codes != old).any(1).mean()),
                "changed_slot_fraction": float((codes != old).mean()),
                "changed_modal_tasks": sum(
                    r["modal_code"] != baseline[r["id"]]["modal_code"] for r in current
                ),
                "skip_slot_fraction": float((codes == 0).mean()),
            }
            drift.append(row)
            table.append(row)
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for stream in [0, 1]:
        rows = [r for r in drift if r["stream"] == stream]
        for ax, metric, label in zip(
            axes,
            ["resident_accuracy", "within_task_modal_agreement"],
            ["Frozen resident D: query accuracy (%)", "Within-task modal-code agreement (%)"],
        ):
            ax.plot(
                [r["outer_updates"] for r in rows],
                [r[metric] * 100 for r in rows],
                marker="o",
                label=f"Outer RNG stream {stream}",
            )
            ax.set_xlabel("Meta outer updates")
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "probe-drift.png", dpi=180)
    save_figure(
        fig,
        out / "probe-drift",
        title="One pretrained generator, two 32-update perturbations; 23 tasks ×32 fixed diagnostic episodes",
        data=table,
        close=True,
    )
    summary = json.loads((args.run / "summary.json").read_text())
    paired = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for col, (metric, label) in enumerate(
        [
            ("nll_difference", "NLL difference at four steps (nats)"),
            ("extra_nll_improvement", "Extra NLL decrease from initial (nats)"),
        ]
    ):
        ax = axes[col]
        for x, r in enumerate(summary["contrasts"]):
            ys = np.array([v[metric] for v in r["paired"]])
            ax.scatter(x + np.linspace(-0.08, 0.08, len(ys)), ys, alpha=0.7)
            ax.scatter(x, ys.mean(), marker="_", s=300, color="black")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_xticks([0, 1], ["Meta stream0", "Meta stream1"])
        ax.set_ylabel(label)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.grid(alpha=0.2)
    for r in summary["contrasts"]:
        for v in r["paired"]:
            paired.append(dict(condition=r["condition"], **v))
    fig.tight_layout()
    fig.savefig(out / "four-step-acquisition.png", dpi=180)
    save_figure(
        fig,
        out / "four-step-acquisition",
        title="16 paired fresh interpreters; 32 training examples and128 fixed validation queries; all exact-query accuracies zero",
        data=paired,
        close=True,
    )
    write_json(out / "drift.json", drift)
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "all96_prediction_arrays_reconstruct_metrics": True,
            "all16_paired_initial_D_hashes_equal": True,
            "all16_D_initialisations_distinct": True,
            "source_sha256": digest(__file__),
            "metrics_sha256": digest(args.run / "metrics.json"),
            "scope": "Exact-replay probe diagnostics and four-step fresh-D acquisition only. Evaluator task IDs stratify the former and never enter training or the label-free random128-query acquisition sample.",
        },
    )
    shutil.copy2(
        Path(__file__).with_name("meta_structure_nli_quick_audit.py"),
        args.run / "executed-audit-source.py.txt",
    )


if __name__ == "__main__":
    main()
