"""Plot frozen NLI histories with loss units and annealing aligned to updates."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    ("gumbel512", "4×512 · endpoint 0.5", "nli-paper-gumbel-20261103-v2/training", "complete", "soft", "main"),
    ("gumbel16cold", "4×16 · endpoint 0.1", "nli-4x16-gumbel-20261115-v4/training", "complete", "soft", "main"),
    ("gumbel16warm", "4×16 · endpoint 0.5", "nli-4x16-temp05-20261115-v5/training", "complete", "soft", "main"),
    ("workspace_hard", "4×64 · workspace / hard STE", "nli-compose-20261102-v1/training", "complete", "hard", "controls"),
    ("workspace_soft", "4×64 · workspace / soft", "nli-compose-20261102-v1/relaxed-training", "complete", "soft", "controls"),
    ("categorical_hard", "4×512 · categorical / hard STE", "nli-paper-control-20261103-v1/training", "complete", "hard", "controls"),
    ("gumbel8stopped", "8×16 · endpoint 0.1 / hard val", "nli-8x16-gumbel-20261114-v3/training", "stopped", "hard", "controls"),
    ("sweep32", "32×64 · endpoint 0.5", "nli-product2048-20261116-v1/campaign/slots32_vocab64", "running", "soft", "live"),
    ("sweep64", "64×32 · endpoint 0.5", "nli-product2048-20261116-v1/campaign/slots64_vocab32", "running", "soft", "live"),
]


def temperature(config, update, part):
    schedule = config.get("annealing")
    if not schedule:
        return config["model"].get("temperature", 1.)
    assert schedule["strategy"] == "exponential"
    f = max(0., min(1., (update - 1) / (schedule["steps"] - 1)))
    s = schedule[part]
    return s["start"] * (s["end"] / s["start"]) ** f


def capture(spec, output, provenance):
    key, label, relative, state, condition, group = spec
    source = ROOT / "runs" / relative
    copied = output / "inputs" / key
    copied.mkdir(parents=True)
    payloads = {}
    for name in ("config.json", "request.json", "progress.jsonl", "validation.json", "initial-validation.json", "status.json", "user-stop.json", "exit.json"):
        path = source / name
        if not path.exists():
            continue
        raw = path.read_bytes()
        (copied / name).write_bytes(raw)
        provenance.append({"source": str(path), "copy": str(copied / name), "sha256": hashlib.sha256(raw).hexdigest()})
        if name.endswith("jsonl"):
            # A live writer can be captured midway through its final append.
            lines = raw.splitlines(keepends=True)
            payloads[name] = [json.loads(line) for line in lines if line.endswith(b"\n")]
        else:
            payloads[name] = json.loads(raw)
    config = payloads.get("config.json", payloads["request.json"]["config"])
    train = payloads["progress.jsonl"]
    assert train and all(a["update"] < b["update"] for a, b in itertools.pairwise(train))
    end = train[-1]["update"]
    if "exit.json" in payloads:
        state = "complete" if payloads["exit.json"]["exit_code"] == 0 else "failed"
    val = [{"update": 0, **payloads["initial-validation.json"]}] + [r for r in payloads["validation.json"] if r["update"] <= end]
    assert all(a["update"] < b["update"] for a, b in itertools.pairwise(val))
    for record in train + val:
        for part, observed in record.get("temperatures", {}).items():
            assert math.isclose(temperature(config, record["update"], part), observed, rel_tol=1e-12)
    workspace = config["model"]["consumer_mode"] == "workspace"
    divisor = 1 if workspace else config["model"]["max_observation_length"]
    tx = [r["update"] for r in train]
    ty = [r["loss"] if workspace else r["nll"] / divisor for r in train]
    vx = [r["update"] for r in val]
    vy = [r["loss"] for r in val]
    va = [100 * r["exact_accuracy"] for r in val]
    return {"key": key, "label": label, "source": str(source), "state": state, "condition": condition, "group": group,
                "config": config, "train": train, "val": val, "end": end, "tx": tx, "ty": ty, "vx": vx, "vy": vy, "va": va, "workspace": workspace}


def figure(runs, output, name, title, note, xmax=100000):
    plt = use_headless()
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(3, len(runs), figsize=(4.6 * len(runs), 8.3), squeeze=False, sharex=True)
    rows = []
    colours = {"train": "#2563a6", "val": "#d65b23", "producer": "#17836a", "interpreter": "#8053a2"}
    for column, run in enumerate(runs):
        loss, accuracy, schedule = axes[:, column]
        loss.set_title(run["label"], fontsize=11, fontweight="bold", pad=13)
        suffix = " (Gumbel)" if run["config"].get("annealing") else ""
        loss.plot(run["tx"], run["ty"], color=colours["train"], lw=.85, alpha=.85, label="Train NLL" + suffix)
        loss.plot(run["vx"], run["vy"], color=colours["val"], lw=1.5, label="Validation NLL")
        loss.set_ylim(bottom=0)
        loss.set_ylabel("NLL / token (nats)")
        loss.legend(fontsize=8, loc="best")
        accuracy.plot(run["vx"], run["va"], color=colours["val"], lw=1.6, marker=".", ms=3)
        accuracy.set_ylim(-3, 107)
        accuracy.set_yticks([0, 25, 50, 75, 100])
        accuracy.set_ylabel("Validation exact match (%)")
        peak = int(np.argmax(run["va"]))
        peak_text = f'Peak {run["va"][peak]:.2f}% at {run["vx"][peak] / 1000:g}k'
        if max(run["va"]) == 0:
            peak_text = "All recorded validations: 0%"
        last_text = "Final" if run["state"] == "complete" else "Latest"
        accuracy.text(.04, .94, f'{peak_text}\n{last_text}: {run["va"][-1]:.2f}% at {run["vx"][-1] / 1000:g}k',
                      va="top", transform=accuracy.transAxes, fontsize=8.8,
                      bbox={"facecolor": "white", "alpha": .88, "edgecolor": "none", "pad": 3})
        for part in ("producer", "interpreter"):
            # Workspace has no categorical-state temperature to plot.
            if run["workspace"] and part == "interpreter":
                continue
            actual_end = min(run["end"], xmax)
            points = sorted(set([0, 1, actual_end] + list(np.linspace(1, actual_end, 201).astype(int))))
            values = [temperature(run["config"], x, part) for x in points]
            schedule.plot(points, values, color=colours[part], lw=1.7,
                          ls="-" if part == "producer" else "--", label=part.capitalize())
            for x, y in zip(points, values):
                rows.append({"run": run["key"], "series": part + "_temperature", "update": x, "value": y,
                                 "units": "temperature", "phase": "observed", "source": run["source"]})
            if run["end"] < min(xmax, run["config"]["updates"]):
                points = np.linspace(run["end"], min(xmax, run["config"]["updates"]), 101).astype(int)
                values = [temperature(run["config"], x, part) for x in points]
                schedule.plot(points, values, color=colours[part], lw=1, ls=":", alpha=.5)
                for x, y in zip(points, values):
                    rows.append({"run": run["key"], "series": part + "_temperature", "update": int(x), "value": y,
                                     "units": "temperature", "phase": "planned_only", "source": run["source"]})
        schedule.set_yscale("log")
        schedule.set_ylim(.08, 10)
        schedule.set_yticks([.1, .5, 1, 2, 8], ["0.1", "0.5", "1", "2", "8"])
        schedule.set_ylabel("Temperature (log scale)")
        schedule.set_xlabel("Optimiser updates")
        schedule.legend(fontsize=8, loc="best")
        schedule.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k"))
        for ax in axes[:, column]:
            ax.set_xlim(0, xmax)
            if run["end"] < xmax:
                ax.axvline(run["end"], color="#667085", ls=":", lw=1)
                ax.axvspan(run["end"], xmax, color="#eef0f3", alpha=.6)
        if run["end"] < xmax:
            end_label = f'{run["state"].capitalize()}: {run["end"] / 1000:g}k recorded'
            schedule.text(.04, .04, end_label, transform=schedule.transAxes, fontsize=8,
                          bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
        for series, xs, ys, unit in (("train_nll_per_token", run["tx"], run["ty"], "nats/token"),
                                     ("val_nll_per_token", run["vx"], run["vy"], "nats/token"),
                                     ("val_exact_accuracy", run["vx"], run["va"], "percent")):
            for x, y in zip(xs, ys):
                rows.append({"run": run["key"], "series": series, "update": x, "value": y,
                                 "units": unit, "phase": "observed", "source": run["source"]})
    fig.text(.5, .015, note, ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .95), h_pad=1.4, w_pad=1.5)
    save_figure(fig, output / name, title=title, data=rows)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.savefig(output / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, output / "plot_nli_training_histories.py")
    provenance = []
    runs = [capture(spec, output, provenance) for spec in RUNS]
    stamp = datetime.now(UTC).isoformat()
    common = "Raw logged points; no smoothing. Training uses sampled minibatches; validation uses held-out tasks. All runs: seed 0."
    figure([r for r in runs if r["group"] == "main"], output, "completed-gumbel",
           "Completed Gumbel runs · losses, validation accuracy and annealing", common + "\nPrimary validation: soft programs, no Gumbel noise. Loss axes have different ranges; update axes are identical.")
    figure([r for r in runs if r["group"] == "controls"], output, "controls-and-stopped",
           "Earlier controls and stopped run · all retained",
           "Workspace runs use a smaller corpus and typed tokens; their loss is not directly comparable to the categorical runs.\n8×16 uses hard-program validation; dotted temperature tails are planned only. No metrics are extended past recorded work.")
    live = [r for r in runs if r["group"] == "live"]
    xmax = math.ceil(max(r["end"] for r in live) / 1000) * 1000
    figure(live, output, "current-sweep", "Current product-2,048 sweep · early-training zoom",
           f"Snapshot: {stamp[:19]} UTC. 16×128 and 8×256 remain queued; no training curves yet.\nAll panels share the zoomed update axis. Both schedules continue to 0.5 at 100k; dotted tails are planned only.", xmax=xmax)
    summary = [{k: r[k] for k in ("key", "label", "state", "condition", "end", "workspace")} | {
        "last_validation_update": r["vx"][-1], "peak_validation_percent": max(r["va"]),
        "peak_update": r["vx"][int(np.argmax(r["va"]))], "latest_validation_percent": r["va"][-1],
        "training_points": len(r["tx"]), "validation_points": len(r["vx"])} for r in runs]
    write_json(output / "provenance.json", {"captured_utc": stamp, "files": provenance, "runs": summary,
        "temperature_check": "All logged producer/interpreter temperatures agree with reconstructed exponential schedules to 1e-12 relative tolerance",
        "training_loss": "Categorical: recorded nll/20 (reuse excluded). Workspace: recorded per-token task loss.",
        "accuracy": "Whole-query exact match; training accuracy was not logged; no test-set curves or preflights included",
        "uncertainty": "Single seed per run; no cross-seed intervals", "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
