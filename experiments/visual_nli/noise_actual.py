"""Direct-logit checks and actual fixed-checkpoint Gumbel argmax invariance."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest
from experiments.visual_nli.model import Generator
from experiments.visual_nli.noise_bound import bound
from experiments.visual_nli.run import read, verify_binding
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, seed_for, write_json


@torch.inference_mode()
def run(primary, pooled, out, device):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bankdir = primary / "confirmation-bank"
    m = read(bankdir / "manifest.json")
    complete = read(bankdir / "complete.json")
    assert digest(bankdir / "images.npy") == complete["images_sha256"]
    ids = [i for i, r in enumerate(m["images"]) if r["role"] == "goal"]
    assert len(ids) == 512
    rgb = torch.from_numpy(np.load(bankdir / "images.npy")[ids]).permute(0, 3, 1, 2).to(device)
    temperatures = [0.1, 0.2, 0.5, 1.0, 2.0, 8.0]
    rows = []
    actual = []
    noise_rng = torch.Generator(device=device).manual_seed(
        seed_for("visual-nli-fixed-noise-check", 20261203)
    )
    u = torch.rand(64, 512, 4, 16, device=device, generator=noise_rng).clamp(
        torch.finfo(torch.float32).eps, 1 - torch.finfo(torch.float32).eps
    )
    noise = -torch.log(-torch.log(u))
    noise_digest = digest_tensor(noise)
    for root in (primary, pooled):
        cfg, _ = verify_binding(root)
        for mode in cfg["modes"]:
            for seed in cfg["seeds"]:
                dest = root / "models" / f"{mode}-seed{seed}"
                saved = torch.load(
                    dest / "checkpoint-24000.pt", map_location="cpu", weights_only=False
                )
                g = Generator(seed).to(device).eval()
                g.load_state_dict(saved["generator"])
                assert module_hash(g) == saved["generator_hash"]
                logits = torch.cat([g.logits(rgb[i : i + 128]) for i in range(0, len(rgb), 128)])
                assert logits.mean(-1).abs().max() < 1e-5
                variance = logits.var(-1, unbiased=False)
                assert variance.max() < 1 + 1e-5 and logits.max() < np.sqrt(15) + 1e-5
                p = logits.softmax(-1)
                peaks = p.max(-1).values
                assert peaks.max() <= bound(16) + 1e-6
                modecode = logits.argmax(-1)
                sample = (logits[None] + noise).argmax(-1)
                samplehash = digest_tensor(sample)
                for tau in temperatures:
                    drawn = ((logits[None] + noise) / tau).argmax(-1)
                    assert torch.equal(drawn, sample)
                    correct = drawn == modecode[None]
                    rows.append(
                        {
                            "mode": mode,
                            "seed": seed,
                            "temperature": tau,
                            "sampled_slot_modal_agreement": float(correct.float().mean()),
                            "sampled_programme_modal_agreement": float(
                                correct.all(-1).float().mean()
                            ),
                            "programmes_sampled": 64 * 512,
                            "noise_tensor_sha256": noise_digest,
                            "argmax_sha256": samplehash,
                        }
                    )
                detail = {
                    "mode": mode,
                    "seed": seed,
                    "checkpoint_sha256": digest(dest / "checkpoint-24000.pt"),
                    "generator_hash": saved["generator_hash"],
                    "logit_min": float(logits.min()),
                    "logit_max": float(logits.max()),
                    "max_abs_slot_mean": float(logits.mean(-1).abs().max()),
                    "slot_variance_min": float(variance.min()),
                    "slot_variance_max": float(variance.max()),
                    "maximum_categorical_probability": float(peaks.max()),
                    "mean_categorical_modal_probability": float(peaks.mean()),
                    "mean_four_slot_modal_probability": float(peaks.prod(-1).mean()),
                    "mean_noiseless_softmax_peak_tau_point5": float(
                        (logits / 0.5).softmax(-1).max(-1).values.mean()
                    ),
                    "same_sampled_argmax_all_temperatures": True,
                }
                actual.append(detail)
                np.savez_compressed(
                    out / f"{mode}-seed{seed}-logits.npz",
                    normalised_logits=logits.cpu().numpy(),
                    goal_indices=np.array(ids),
                )
    assert len(actual) == 12
    plt = use_headless()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colours = {
        "whole": "#0072B2",
        "pooled": "#E69F00",
        "shared": "#009E73",
        "slot_specific": "#CC79A7",
    }
    for ax, key, title in zip(
        axes,
        ["sampled_slot_modal_agreement", "sampled_programme_modal_agreement"],
        ["One symbol slot", "Entire four-symbol programme"],
    ):
        for mode in ["whole", "pooled", "shared", "slot_specific"]:
            values = np.array(
                [
                    [
                        next(
                            r[key]
                            for r in rows
                            if r["mode"] == mode and r["seed"] == seed and r["temperature"] == tau
                        )
                        for tau in temperatures
                    ]
                    for seed in range(3)
                ]
            )
            for y in values:
                ax.plot(temperatures, y * 100, color=colours[mode], alpha=0.25, lw=0.7)
            ax.plot(temperatures, values.mean(0) * 100, "o-", color=colours[mode], label=mode)
        ax.axhline(
            (bound(16) if key == "sampled_slot_modal_agreement" else bound(16) ** 4) * 100,
            color="grey",
            ls="--",
            label="V=16 upper bound",
        )
        ax.set_xscale("log")
        ax.set_xticks(temperatures, [str(t) for t in temperatures])
        ax.set_ylim(0, 103)
        ax.set_title(title)
        ax.set_xlabel("Output softmax temperature at fixed logits")
        ax.set_ylabel("Noisy draw equals noiseless argmax (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        out / "actual-temperature-invariance",
        title="All12 fixed generators; same64Gumbel draws per512independent goal images; not task accuracy",
        data=rows,
    )
    fig.savefig(out / "actual-temperature-invariance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "models": 12,
            "all_direct_logits_zero_mean_variance_at_most_one": True,
            "same_Gumbel_draws_across_models_and_temperatures": True,
            "all_sampled_argmax_arrays_identical_across_temperatures": True,
            "noise_order": "(normalised_logits + unit_scale_Gumbel) / temperature",
            "proof_bound": bound(16),
            "not_a_task_accuracy_bound": True,
            "bank_manifest_sha256": complete["manifest_sha256"],
            "actual": actual,
        },
    )


def digest_tensor(tensor):
    import hashlib

    return hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--pooled", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    run(a.primary, a.pooled, a.output, a.device)


if __name__ == "__main__":
    main()
