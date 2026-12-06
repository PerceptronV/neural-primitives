"""Combine the original nine and prospectively added three controls; never select seeds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.visual_nli.model import Generator, Interpreter
from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def combine(primary, control, out):
    out.mkdir(parents=True, exist_ok=True)
    audits = [read(p / "confirmation-audit.json") for p in (primary, control)]
    assert all(a["passed"] for a in audits)
    assert audits[0]["bank_manifest_sha256"] == audits[1]["bank_manifest_sha256"]
    aggregate = {**audits[0]["aggregate"], **audits[1]["aggregate"]}
    modes = ["whole", "pooled", "shared", "slot_specific"]
    labels = [
        "Whole\nmessage",
        "Pooled\nembeddings",
        "Shared\npredicates",
        "Slot-specific\ndictionaries",
    ]
    colours = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    csv = []
    models = {}
    for mode in modes:
        root = control if mode == "pooled" else primary
        for seed in range(3):
            dest = root / "models" / f"{mode}-seed{seed}"
            s = read(dest / "summary.json")
            models[f"{mode}-seed{seed}"] = {
                "source_run": str(root),
                "parameters": s["parameters"],
                "elapsed_seconds": s["elapsed_seconds"],
                "hashes": {
                    k: s[k]
                    for k in (
                        "generator_hash",
                        "interpreter_hash",
                        "order_sha256",
                        "noise_first64_sha256",
                    )
                },
                "updates": s["updates"],
            }
            assert s["updates"] == 24000
            reference = read(primary / "models" / f"shared-seed{seed}" / "summary.json")
            assert (
                s["order_sha256"] == reference["order_sha256"]
                and s["noise_first64_sha256"] == reference["noise_first64_sha256"]
            )
            for key in ("generator", "consumer_vision", "consumer_score"):
                assert s["initial_hashes"][key] == reference["initial_hashes"][key]
            if mode == "pooled":
                assert (
                    s["parameters"] == reference["parameters"]
                    and s["initial_hashes"]["consumer"] == reference["initial_hashes"]["consumer"]
                )
        for partition, conditions in aggregate[mode].items():
            for condition, groups in conditions.items():
                for group, statistics in groups.items():
                    for seed, value in enumerate(statistics["seeds"]):
                        csv.append(
                            {
                                "mode": mode,
                                "partition": partition,
                                "condition": condition,
                                "group": group,
                                "seed": seed,
                                "accuracy": value,
                            }
                        )
    plt = use_headless()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, partition, title in zip(
        axes,
        ["old_id", "old_ood", "bidirectional", "confirmation"],
        ["Original ID", "Original OOD", "Both target directions", "New matched-nuisance images"],
    ):
        for j, (mode, colour) in enumerate(zip(modes, colours)):
            for offset, condition, marker in [(-0.08, "hard", "o"), (0.08, "soft", "x")]:
                s = aggregate[mode][partition][condition]["all"]
                ax.scatter(
                    np.full(3, j + offset),
                    np.array(s["seeds"]) * 100,
                    c=colour,
                    marker=marker,
                    s=26,
                    label=condition if j == 0 else None,
                )
                if condition == "hard":
                    ax.errorbar(
                        j + offset,
                        s["mean"] * 100,
                        s["sample_sd"] * 100,
                        color=colour,
                        capsize=4,
                        fmt="_",
                    )
        ax.set_xticks(range(4), labels, fontsize=8)
        ax.set_ylim(0, 103)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Accuracy (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        out / "all-twelve-accuracy",
        title="Twelve fixed-final models; circles hard primary, crosses soft; error bars are between-seed SD",
        data=csv,
    )
    fig.savefig(out / "all-twelve-accuracy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, group, title in zip(
        axes,
        ["id_target_id_board", "id_target_ood_board", "ood_target"],
        ["ID goal / ID board", "ID goal / OOD-containing board", "OOD goal"],
    ):
        for j, (mode, colour) in enumerate(zip(modes, colours)):
            for off, partition, marker in [
                (-0.08, "bidirectional", "o"),
                (0.08, "confirmation", "^"),
            ]:
                s = aggregate[mode][partition]["hard"][group]
                ax.scatter(
                    np.full(3, j + off),
                    np.array(s["seeds"]) * 100,
                    c=colour,
                    marker=marker,
                    label=partition if j == 0 else None,
                )
        ax.set_xticks(range(4), labels, fontsize=8)
        ax.set_ylim(0, 103)
        ax.set_title(title)
        ax.set_ylabel("Hard programme accuracy (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        out / "all-twelve-directional",
        title="Both directions remain explicit; old and independent nuisance-matched images",
        data=csv,
    )
    fig.savefig(out / "all-twelve-directional.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    edits = []
    for mode in modes:
        root = control if mode == "pooled" else primary
        for seed in range(3):
            e = read(root / "models" / f"{mode}-seed{seed}" / "edits.json")
            for group, stat in e.items():
                for condition in ("rewrite", "random", "target_code"):
                    edits.append(
                        {
                            "mode": mode,
                            "seed": seed,
                            "group": group,
                            "condition": condition,
                            "accuracy": stat[condition],
                        }
                    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, group in zip(axes, ["all", "id", "ood_touch"]):
        for j, (mode, colour) in enumerate(zip(modes, colours)):
            for off, condition, marker in [
                (-0.15, "rewrite", "o"),
                (0, "random", "x"),
                (0.15, "target_code", "^"),
            ]:
                v = [
                    r["accuracy"] * 100
                    for r in edits
                    if r["mode"] == mode and r["group"] == group and r["condition"] == condition
                ]
                ax.scatter(
                    np.full(3, j + off),
                    v,
                    c=colour,
                    marker=marker,
                    label=condition if j == 0 else None,
                )
        ax.set_xticks(range(4), labels, fontsize=8)
        ax.set_ylim(0, 103)
        ax.set_title(group)
        ax.set_ylabel("Target selection (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        out / "all-twelve-edits",
        title="Fixed training-fitted symbol overwrites; held-out contexts, all three seeds",
        data=edits,
    )
    fig.savefig(out / "all-twelve-edits.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_json(
        out / "summary.json",
        {
            "aggregate": aggregate,
            "models": models,
            "all_twelve_fixed_endpoints": True,
            "matched_common_initialisation_and_streams": True,
            "shared_pooled_identical_initial_parameters": True,
            "scope": "Three independent seeds; old development corpus plus preregistered new matched-nuisance images, not new semantic families; no model selection",
        },
    )


@torch.inference_mode()
def trace_example(primary, out, device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m = read(primary / "confirmation-bank/manifest.json")
    rgb = np.load(primary / "confirmation-bank/images.npy")
    r = m["rows"][0]
    bank = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device)
    saved = torch.load(
        primary / "models/shared-seed0/checkpoint-24000.pt", map_location="cpu", weights_only=False
    )
    g = Generator(0).to(device).eval()
    d = Interpreter("shared", 0).to(device).eval()
    g.load_state_dict(saved["generator"])
    d.load_state_dict(saved["interpreter"])
    program = g(bank[[r["goal"]]], 0.5, True)
    code = program.argmax(-1)[0].cpu().tolist()
    logits, states = d(
        bank[torch.tensor([r["candidates"]], device=device)], program, 0.5, trace=True
    )
    prob = np.concatenate([np.full((1, 7), 1 / 7), states[0].cpu().numpy()])
    assert np.allclose(prob.sum(-1), 1)
    assert np.allclose(prob[-1], F.softmax(logits, dim=-1)[0].cpu().numpy())
    plt = use_headless()
    fig = plt.figure(figsize=(11, 5))
    gs = fig.add_gridspec(2, 8, height_ratios=[1, 2], hspace=0.25, wspace=0.08)
    for col, ix in enumerate([r["goal"], *r["candidates"]]):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(rgb[ix])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            "Goal"
            if col == 0
            else f"Candidate {col - 1}" + (" ✓" if col - 1 == r["target"] else ""),
            fontsize=8,
        )
    ax = fig.add_subplot(gs[1, 1:])
    im = ax.imshow(prob, aspect="auto", vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(7), range(7))
    ax.set_yticks(range(5), ["Uniform", *[f"Symbol {s}" for s in code]])
    for y, x in product_indices(prob.shape):
        ax.text(
            x,
            y,
            f"{prob[y, x]:.2f}",
            ha="center",
            va="center",
            color="white" if prob[y, x] > 0.55 else "black",
            fontsize=9,
        )
    ax.grid(False)
    ax.set_xlabel("Candidate position")
    fig.colorbar(im, ax=ax, label="Selection probability", fraction=0.025, pad=0.02)
    data = [
        {
            "state": y,
            "symbol": -1 if y == 0 else code[y - 1],
            "candidate": x,
            "probability": float(prob[y, x]),
            "is_target": x == r["target"],
            "record_id": r["id"],
        }
        for y, x in product_indices(prob.shape)
    ]
    save_figure(
        fig,
        out / "fixed-execution-trace",
        title="Shared predicates, seed0, fixed first confirmation query; hard symbols and soft selection state",
        data=data,
    )
    fig.savefig(out / "fixed-execution-trace.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_json(
        out / "fixed-execution-trace.json",
        {
            "selection": "Fixed first confirmation record and seed0, not selected for success",
            "record": r,
            "code": code,
            "predicted": int(logits.argmax(-1)),
            "target": r["target"],
            "probabilities": prob.tolist(),
        },
    )


def product_indices(shape):
    return ((y, x) for y in range(shape[0]) for x in range(shape[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    combine(a.primary, a.control, a.output)
    trace_example(a.primary, a.output, a.device)


if __name__ == "__main__":
    main()
