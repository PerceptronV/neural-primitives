"""Independent full-ledger verification and seed-level visual-NLI figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.visual_nli.model import Generator, Interpreter
from experiments.visual_nli.run import read, verify_binding
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, write_json


def report(out):
    cfg, _binding = verify_binding(out)
    manifest = read(Path(cfg["dataset"]) / "manifest.json")
    rows = {
        "old_id": manifest["splits"]["val_id"],
        "old_ood": manifest["splits"]["test_ood"],
        "bidirectional": read(out / "bidirectional.json"),
    }
    summaries = {}
    initial = {}
    orders = {}
    noise = {}
    csv = []
    curves = []
    for seed in cfg["seeds"]:
        for mode in cfg["modes"]:
            d = out / "models" / f"{mode}-seed{seed}"
            s = read(d / "summary.json")
            assert read(d / "status.json")["stage"] == "complete" and s["updates"] == cfg["updates"]
            initial.setdefault(seed, s["initial_hashes"])
            orders.setdefault(seed, s["order_sha256"])
            noise.setdefault(seed, s["noise_first64_sha256"])
            for k in ("generator", "consumer_vision", "consumer_score"):
                assert initial[seed][k] == s["initial_hashes"][k]
            assert orders[seed] == s["order_sha256"] and noise[seed] == s["noise_first64_sha256"]
            for name, rr in rows.items():
                a = np.load(d / f"{name}.npz")
                targets = np.array([r["target"] for r in rr])
                assert np.array_equal(targets, a["target"])
                for condition in ("hard", "soft", "no_code", "shuffle"):
                    hit = a[condition + "_predicted"] == targets
                    assert float(hit.mean()) == s["final"][name][condition]["accuracy"]
                    assert np.isclose(
                        a[condition + "_nll"].mean(), s["final"][name][condition]["nll"]
                    )
                    csv.append(
                        {
                            "mode": mode,
                            "seed": seed,
                            "partition": name,
                            "condition": condition,
                            "accuracy": float(hit.mean()),
                            "nll": float(a[condition + "_nll"].mean()),
                        }
                    )
            recovery = torch.load(
                d / f"checkpoint-{cfg['updates']}.pt", map_location="cpu", weights_only=False
            )
            assert {int(v["step"]) for v in recovery["optimiser"]["state"].values()} == {
                cfg["updates"]
            }
            g = Generator(seed, cfg["slots"], cfg["vocabulary"])
            c = Interpreter(mode, seed, cfg["slots"], cfg["vocabulary"])
            g.load_state_dict(recovery["generator"])
            c.load_state_dict(recovery["interpreter"])
            assert module_hash(g) == s["generator_hash"] and module_hash(c) == s["interpreter_hash"]
            assert all(
                torch.isfinite(v).all()
                for v in [*g.state_dict().values(), *c.state_dict().values()]
            )
            for r in read(d / "validation.json"):
                curves.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "updates": r["updates"],
                        "hard_accuracy": r["hard"]["accuracy"],
                        "soft_accuracy": r["soft"]["accuracy"],
                        "generator_temperature": r["generator_temperature"],
                        "interpreter_temperature": r["interpreter_temperature"],
                    }
                )
            summaries[f"{mode}-seed{seed}"] = s
    aggregate = {}
    for mode in cfg["modes"]:
        aggregate[mode] = {}
        for name in rows:
            aggregate[mode][name] = {}
            for condition in ("hard", "soft", "no_code", "shuffle"):
                vals = [
                    summaries[f"{mode}-seed{s}"]["final"][name][condition]["accuracy"]
                    for s in cfg["seeds"]
                ]
                aggregate[mode][name][condition] = {
                    "mean": float(np.mean(vals)),
                    "sample_sd": float(np.std(vals, ddof=1)),
                    "seeds": vals,
                }
    write_json(
        out / "summary.json",
        {
            "aggregate": aggregate,
            "scope": "Three independent G/D training seeds; fixed-final hard primary; exposed development corpus; no model selection",
            "updates": cfg["updates"],
            "models": len(summaries),
            "parameters": {m: summaries[f"{m}-seed0"]["parameters"] for m in cfg["modes"]},
            "worker_seconds": {
                m: [summaries[f"{m}-seed{s}"]["elapsed_seconds"] for s in cfg["seeds"]]
                for m in cfg["modes"]
            },
        },
    )
    plt = use_headless()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    colours = ["#0072B2", "#009E73", "#D55E00"]
    for ax, name in zip(axes, rows):
        for i, (mode, colour) in enumerate(zip(cfg["modes"], colours)):
            hard = aggregate[mode][name]["hard"]
            soft = aggregate[mode][name]["soft"]
            ax.scatter(np.full(3, i) - 0.08, np.array(hard["seeds"]) * 100, c=colour, marker="o")
            ax.scatter(np.full(3, i) + 0.08, np.array(soft["seeds"]) * 100, c=colour, marker="x")
            ax.plot([i - 0.15, i + 0.15], [100 * hard["mean"]] * 2, color=colour, lw=2)
        ax.set_xticks(
            range(len(cfg["modes"])),
            [
                {
                    "whole": "Whole\nmessage",
                    "shared": "Shared\npredicates",
                    "slot_specific": "Slot-specific\ndictionaries",
                    "pooled": "Pooled\nembeddings",
                }[m]
                for m in cfg["modes"]
            ],
        )
        ax.set_ylim(0, 103)
        ax.set_ylabel("Exact accuracy (%)")
        ax.set_title(name)
    fig.tight_layout()
    save_figure(
        fig,
        out / "final-accuracy",
        title="Visual NLI: fixed-final hard circles and soft crosses; three independent seeds",
        data=csv,
    )
    fig.savefig(out / "final-accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ages = sorted({r["updates"] for r in curves})
    for mode, colour in zip(cfg["modes"], colours):
        for condition, style in [("hard", "-"), ("soft", "--")]:
            values = np.array(
                [
                    [
                        next(
                            r[condition + "_accuracy"]
                            for r in curves
                            if r["mode"] == mode and r["seed"] == s and r["updates"] == a
                        )
                        for a in ages
                    ]
                    for s in cfg["seeds"]
                ]
            )
            axes[0].plot(
                ages, values.mean(0) * 100, style, color=colour, label=f"{mode} {condition}"
            )
            axes[0].fill_between(
                ages,
                (values.mean(0) - values.std(0, ddof=1)) * 100,
                (values.mean(0) + values.std(0, ddof=1)) * 100,
                color=colour,
                alpha=0.1,
            )
    axes[0].set_ylabel("ID accuracy (%)")
    axes[0].legend(ncol=2, fontsize=8)
    for key in ("generator_temperature", "interpreter_temperature"):
        axes[1].plot(
            ages, [next(r[key] for r in curves if r["updates"] == a) for a in ages], label=key
        )
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Updates")
    axes[1].set_ylabel("Temperature")
    axes[1].legend()
    fig.tight_layout()
    save_figure(
        fig,
        out / "learning-curves",
        title="Visual NLI: ID learning and registered annealing schedules",
        data=curves,
    )
    fig.savefig(out / "learning-curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "models": len(summaries),
            "all_final_adam_steps": cfg["updates"],
            "complete_predictions": True,
            "paired_generator_vision_score_initialisations": True,
            "paired_sampling_and_noise_first64": True,
            "source_binding": True,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    torch.set_num_threads(1)
    report(a.output)


if __name__ == "__main__":
    main()
