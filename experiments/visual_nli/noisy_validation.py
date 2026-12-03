"""Frozen paired-noise task evaluation on a prospectively fixed new-image subset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.object_selection.data import digest
from experiments.visual_nli.model import Generator, Interpreter
from experiments.visual_nli.run import module_hash, read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


@torch.inference_mode()
def evaluate(roots, out):
    torch.set_num_threads(2)
    request = read(out / "request.json")
    source = roots[0] / "confirmation-bank"
    assert digest(source / "manifest.json") == request["manifest_sha256"]
    manifest = read(source / "manifest.json")
    rows = [manifest["rows"][i] for i in request["indices"]]
    goals = np.array([r["goal"] for r in rows])
    unique = np.unique(goals)
    assert len(unique) == 512 and np.array_equal(goals, np.repeat(unique, 2))
    targets = torch.tensor([r["target"] for r in rows])
    candidates = torch.tensor([r["candidates"] for r in rows])
    categories = np.array([manifest["images"][i]["category"] for i in unique])
    _, clusters = np.unique(categories, axis=0, return_inverse=True)
    assert np.array_equal(np.bincount(clusters), np.full(64, 8))
    bank = torch.from_numpy(np.load(source / "images.npy")).permute(0, 3, 1, 2)
    generator = torch.Generator().manual_seed(request["draw_seed"])
    u = torch.rand(8, 512, 4, 16, generator=generator).clamp(
        torch.finfo(torch.float32).eps, 1 - torch.finfo(torch.float32).eps
    )
    noise = -torch.log(-torch.log(u))
    np.savez_compressed(
        out / "paired-noise.npz",
        uniform=u.numpy(),
        gumbel=noise.numpy(),
        indices=request["indices"],
        goals=unique,
        clusters=clusters,
    )
    bs = np.random.default_rng(request["bootstrap_seed"]).integers(
        0, 64, (request["bootstrap_replicates"], 64)
    )
    records = []
    paired = []
    audit = []
    for root in roots:
        cfg = read(root / "config.json")
        for mode in cfg["modes"]:
            for seed in cfg["seeds"]:
                name = (
                    f"{'hard_forward' if cfg.get('hard_forward') else 'relaxed'}-{mode}-seed{seed}"
                )
                checkpoint = root / "models" / f"{mode}-seed{seed}" / "checkpoint-24000.pt"
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
                assert saved["updates"] == 24000
                g = Generator(seed).eval()
                g.load_state_dict(saved["generator"])
                d = Interpreter(mode, seed).eval()
                d.load_state_dict(saved["interpreter"])
                before = module_hash(g), module_hash(d)
                logits = torch.cat(
                    [g.logits(bank[unique[i : i + 128]]) for i in range(0, 512, 128)]
                )
                features = torch.zeros(len(bank), 64)
                used = torch.unique(candidates)
                for i in range(0, len(used), 128):
                    features[used[i : i + 128]] = d.vision(bank[used[i : i + 128]])
                visual = features[candidates]
                tau_g = cfg["generator_temperature"][-1]
                tau_d = cfg["interpreter_temperature"][-1]
                assert tau_g == tau_d == 0.5
                predicted = np.zeros((4, 8, 512, 2), dtype=np.int64)
                nll = np.zeros_like(predicted, dtype=np.float64)
                qs = (logits / tau_g).softmax(-1)
                qh = F.one_hot(logits.argmax(-1), 16).float()
                channelagreement = []
                for draw in range(8):
                    noisyq = ((logits + noise[draw]) / tau_g).softmax(-1)
                    noisyh = F.one_hot(noisyq.argmax(-1), 16).float()
                    channelagreement.append((noisyh.argmax(-1) == qh.argmax(-1)).all(-1).numpy())
                    for condition, q in enumerate((qs, qh, noisyq, noisyh)):
                        if draw and condition < 2:
                            predicted[condition, draw] = predicted[condition, 0]
                            nll[condition, draw] = nll[condition, 0]
                            continue
                        repeated = q.repeat_interleave(2, dim=0)
                        scores = torch.cat(
                            [
                                d.from_features(visual[i : i + 128], repeated[i : i + 128], tau_d)
                                for i in range(0, 1024, 128)
                            ]
                        )
                        predicted[condition, draw] = scores.argmax(-1).numpy().reshape(512, 2)
                        nll[condition, draw] = (
                            F.cross_entropy(scores, targets, reduction="none")
                            .numpy()
                            .reshape(512, 2)
                        )
                # Independent direct-pixel and cached-feature path check, same deterministic hard programme.
                direct = d(bank[candidates[:16]], g(bank[goals[:16]], tau_g, True), tau_d)
                cached = d.from_features(visual[:16], qh.repeat_interleave(2, 0)[:16], tau_d)
                assert torch.allclose(direct, cached, atol=2e-5, rtol=2e-5)
                assert before == (module_hash(g), module_hash(d))
                truth = targets.numpy().reshape(512, 2)
                correct = predicted == truth[None, None]
                category_accuracy = np.stack(
                    [correct[:, :, clusters == c].mean((1, 2, 3)) for c in range(64)], axis=1
                )
                for ci, condition in enumerate(request["conditions"]):
                    sampled = category_accuracy[ci, bs].mean(1)
                    records.append(
                        {
                            "mode": mode,
                            "seed": seed,
                            "training_channel": "hard_forward"
                            if cfg.get("hard_forward")
                            else "relaxed",
                            "condition": condition,
                            "accuracy": float(correct[ci].mean()),
                            "nll": float(nll[ci].mean()),
                            "conditional_category_bootstrap_low": float(
                                np.quantile(sampled, 0.025)
                            ),
                            "conditional_category_bootstrap_high": float(
                                np.quantile(sampled, 0.975)
                            ),
                        }
                    )
                for left, right, label in [
                    (2, 0, "noisy_soft_minus_deterministic_soft"),
                    (3, 1, "noisy_hard_minus_MAP"),
                    (3, 2, "hardening_noisy_programme"),
                ]:
                    delta = category_accuracy[left] - category_accuracy[right]
                    sampled = delta[bs].mean(1)
                    paired.append(
                        {
                            "model": name,
                            "comparison": label,
                            "accuracy_difference": float(delta.mean()),
                            "category_paired_bootstrap_low": float(np.quantile(sampled, 0.025)),
                            "category_paired_bootstrap_high": float(np.quantile(sampled, 0.975)),
                        }
                    )
                np.savez_compressed(
                    out / f"{name}.npz",
                    predicted=predicted,
                    target=truth,
                    nll=nll,
                    category_accuracy=category_accuracy,
                    modal_programme_agreement=np.array(channelagreement),
                )
                audit.append(
                    {
                        "model": name,
                        "checkpoint_sha256": digest(checkpoint),
                        "parameters_unchanged": True,
                        "cached_direct_path_checked": True,
                        "modal_programme_agreement": float(np.mean(channelagreement)),
                    }
                )
                write_json(
                    out / "progress.json", {"completed": [r["model"] for r in audit], "models": 18}
                )
    assert len(audit) == 18
    write_json(
        out / "summary.json",
        {
            "passed": True,
            "rows": records,
            "paired_contrasts": paired,
            "audits": audit,
            "noise_sha256": digest(out / "paired-noise.npz"),
            "uncertainty": request["uncertainty"],
            "scope": "Frozen task-level counterfactual. Noise draws do not count as training-seed replication. Actual training forward was noisy-soft for twelve models and noisy-hard for six STE models; no inference about training causality.",
        },
    )
    keys = [
        ("whole", "relaxed"),
        ("pooled", "relaxed"),
        ("shared", "relaxed"),
        ("slot_specific", "relaxed"),
        ("pooled", "hard_forward"),
        ("shared", "hard_forward"),
    ]
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (field, title) in zip(
        axes, [("accuracy", "Task accuracy (%)"), ("nll", "Negative log likelihood")]
    ):
        for j, (mode, channel) in enumerate(keys):
            for k, (condition, colour) in enumerate(
                zip(request["conditions"], ["#0072B2", "#009E73", "#E69F00", "#CC79A7"])
            ):
                yy = [
                    r[field] * (100 if field == "accuracy" else 1)
                    for r in records
                    if r["mode"] == mode
                    and r["training_channel"] == channel
                    and r["condition"] == condition
                ]
                ax.scatter(
                    np.full(3, j) + (k - 1.5) * 0.13,
                    yy,
                    color=colour,
                    s=18,
                    label=condition.replace("_", " ") if j == 0 else None,
                )
        ax.set_xticks(
            range(6),
            ["Whole", "Pooled", "Shared", "Slot-specific", "Pooled STE", "Shared STE"],
            rotation=30,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel(title)
        if field == "accuracy":
            ax.set_ylim(0, 103)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save_figure(
        fig,
        out / "noise-task-counterfactual",
        title="Frozen new-image evaluation: 1,024 fixed boards, 8 paired draws; each point is one independently trained model",
        data=records,
    )
    fig.savefig(out / "noise-task-counterfactual.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--roots", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    evaluate(a.roots, a.output)
