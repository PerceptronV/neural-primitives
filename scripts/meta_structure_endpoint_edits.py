"""Prospective richer-editor replication across paired meta/anchor endpoints."""

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np

from experiments.object_selection.data import digest
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def read(p):
    return json.loads(Path(p).read_text())


def helper(path):
    spec = importlib.util.spec_from_file_location("bound_edit_analysis", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def report(source, out, m):
    m.check_binding(source)
    for name, sha in read(out / "preparation.json")["files"].items():
        assert digest(out / name) == sha
    cfg, behaviour, structure = (
        read(source / "config.json"),
        read(out / "behaviour.json"),
        read(out / "structure.json"),
    )
    rows = read(source / "edit-trials.json")
    target = np.array([r["target"] for r in rows])
    labels = ["original", *sorted(k for k in cfg["conditions"] if k != "original")]
    table = []
    for label in labels:
        for seed in cfg["consumer_seeds"]:
            arr = np.load(out / f"{label}-{seed}-predictions.npz")
            for key in arr.files:
                assert (
                    float((arr[key] == target).mean())
                    == behaviour[label][str(seed)][key]["accuracy"]
                )
            for kind in m.KINDS:
                v = behaviour[label][str(seed)]
                raw = v[f"{kind}__0"]["accuracy"]
                null = float(np.mean([v[f"{kind}__{j}"]["accuracy"] for j in range(1, 11)]))
                table.append(
                    {
                        "condition": label,
                        "consumer_seed": seed,
                        "editor": kind,
                        "accuracy": raw,
                        "null_accuracy": null,
                        "target_code_accuracy": v["target_code__0"]["accuracy"],
                        "null_adjusted": raw - null,
                    }
                )
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, adjusted in zip(axes, [False, True]):
        for kind, name, colour in [
            ("overwrite_exact", "Fixed overwrite", "#999999"),
            ("symbol_lookup", "Per-slot symbol maps", "#367ca5"),
            ("ridge_linear", "Cross-slot linear maps", "#bd5b37"),
        ]:
            values = (
                np.array(
                    [
                        [
                            r["null_adjusted" if adjusted else "accuracy"]
                            for r in table
                            if r["condition"] == lab and r["editor"] == kind
                        ]
                        for lab in labels
                    ]
                )
                * 100
            )
            ax.errorbar(
                np.arange(len(labels)),
                values.mean(1),
                yerr=values.std(1, ddof=1),
                fmt="o-",
                label=name,
                color=colour,
            )
        ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
        ax.set_ylabel(
            "Exact intended target (% points)" if adjusted else "Exact intended target (%)"
        )
        ax.set_title("Minus matched calibration control" if adjusted else "Held-out context edits")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "endpoint-edit-transfer.png", dpi=180)
    save_figure(
        fig,
        out / "endpoint-edit-transfer",
        title="Paired outer seeds; three fresh interpreters each; bars are interpreter SD",
        data=table,
        close=True,
    )
    contrasts = {}
    for label in (name for name in labels if name != "original"):
        contrasts[label] = {}
        for kind in m.KINDS:
            contrasts[label][kind] = [
                behaviour[label][str(seed)][f"{kind}__0"]["accuracy"]
                - behaviour["original"][str(seed)][f"{kind}__0"]["accuracy"]
                for seed in cfg["consumer_seeds"]
            ]
    write_json(
        out / "summary.json",
        {
            "structure": structure,
            "edit_rows": table,
            "paired_differences_vs_original": contrasts,
            "scope": "Outer seeds share one inherited generator within this campaign. Three paired fresh interpreters. Editors use diagnostic semantic direction labels; no proof of native operators.",
        },
    )
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "all_prediction_counts_reconstructed": True,
            "workers": len(labels) * len(cfg["consumer_seeds"]),
            "records_per_worker": len(rows),
            "helper_sha256": digest(out / "source.py"),
            "reporter_sha256": digest(__file__),
        },
    )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("mode", choices=["prepare", "execute", "report"])
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    path = (
        Path(__file__).with_name("meta_structure_frozen.py")
        if a.mode == "prepare"
        else a.output / "source.py"
    )
    m = helper(path)
    m.LABELS = tuple(read(a.source / "config.json")["conditions"])
    if a.mode == "prepare":
        m.prepare(a.source, a.output)
        shutil.copy2(__file__, a.output / "endpoint.py")
    elif a.mode == "execute":
        assert all(
            read(a.source / "learners" / f"{label}-{seed}" / "status.json")["stage"] == "complete"
            for label in m.LABELS
            for seed in read(a.source / "config.json")["consumer_seeds"]
        )
        m.execute(a.source, a.output, a.device)
    else:
        assert read(a.output / "status.json")["stage"] == "complete"
        report(a.source, a.output, m)


if __name__ == "__main__":
    main()
