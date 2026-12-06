"""Analytical and numerical vocabulary-dependent Gumbel reliability under LayerNorm."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def bound(vocab):
    return 1 / (1 + (vocab - 1) * math.exp(-vocab / math.sqrt(vocab - 1)))


def run(out, primary, pooled):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026120317)
    rows = []
    verification = []
    for v in [2, 4, 8, 16, 32, 64, 128, 256, 512]:
        x = np.full(v, -1 / math.sqrt(v - 1))
        x[0] = math.sqrt(v - 1)
        p = np.exp(x - x.max())
        p /= p.sum()
        assert (
            abs(x.mean()) < 1e-12
            and abs(np.mean(x * x) - 1) < 1e-12
            and abs(p[0] - bound(v)) < 1e-12
        )
        wins = 0
        draws = 200000
        for start in range(0, draws, 2000):
            noise = -np.log(-np.log(rng.random((min(2000, draws - start), v))))
            score = x + noise
            a = np.argmax(score / 8, axis=-1)
            b = np.argmax(score / 0.1, axis=-1)
            assert np.array_equal(a, b)
            wins += int((a == 0).sum())
        empirical = wins / draws
        se = math.sqrt(bound(v) * (1 - bound(v)) / draws)
        assert abs(empirical - bound(v)) < max(6 * se, 6 / draws)
        rows.append(
            {
                "vocabulary": v,
                "max_single_slot_modal_agreement": bound(v),
                "max_four_slot_modal_agreement": bound(v) ** 4,
                "minimum_any_slot_flip_probability": 1 - bound(v) ** 4,
                "monte_carlo_single_slot": empirical,
                "draws": draws,
            }
        )
        verification.append(
            {
                "vocabulary": v,
                "tight_bound_achieved": True,
                "temperature8_vs_point1_same_argmax_all_draws": True,
                "within_six_binomial_standard_errors": True,
            }
        )
    actual = []
    for root in (primary, pooled):
        for path in sorted((root / "models").glob("*/summary.json")):
            summary = read(path)
            a = np.load(path.parent / "bidirectional.npz")
            rr = read(root / "bidirectional.json")
            _, ix = np.unique([r["goal"] for r in rr], return_index=True)
            q = a["soft_codes"][ix].astype(np.float64)
            # At final tau=.5: noiseless q=softmax(logits/.5), so Gumbel categorical probabilities are proportional to sqrt(q).
            probabilities = np.sqrt(q)
            probabilities /= probabilities.sum(-1, keepdims=True)
            peak = probabilities.max(-1)
            assert peak.max() <= bound(16) + 1e-6
            actual.append(
                {
                    "mode": summary["mode"],
                    "seed": summary["seed"],
                    "generator_hash": summary["generator_hash"],
                    "unique_goal_images": len(ix),
                    "mean_noiseless_relaxed_peak_at_tau_point5": float(q.max(-1).mean()),
                    "mean_hard_gumbel_modal_slot_probability": float(peak.mean()),
                    "mean_probability_all_four_slots_match_noiseless_argmax": float(
                        peak.prod(-1).mean()
                    ),
                    "maximum_slot_probability": float(peak.max()),
                }
            )
    write_json(
        out / "verification.json",
        {
            "passed": True,
            "analytical_assumptions": "Non-affine zero-mean LayerNorm with per-slot variance<=1; independent unit-scale standard Gumbel perturbations added before positive temperature division",
            "tight_bound_proof": "For top logit a, zero mean and variance<=1 imply a<=sqrt(V-1). Jensen gives sum_other exp(b-a)>=(V-1)exp(-Va/(V-1)), hence pmax<=[1+(V-1)exp(-V/sqrt(V-1))]^-1. Equality at a=sqrt(V-1), all other logits=-1/sqrt(V-1), in the zero-epsilon limit.",
            "not_a_task_accuracy_bound": "Different sampled programmes can execute the same function or be corrected by D; this bounds exact modal-symbol/programme agreement only.",
            "checks": verification,
            "actual_completed_models": actual,
        },
    )
    plt = use_headless()
    fig, ax = plt.subplots(figsize=(7, 4))
    vs = np.arange(2, 513)
    b = np.array([bound(int(v)) for v in vs])
    ax.plot(vs, b * 100, label="One slot")
    ax.plot(vs, b**4 * 100, label="All four slots")
    ax.scatter(
        [r["vocabulary"] for r in rows],
        [r["monte_carlo_single_slot"] * 100 for r in rows],
        s=18,
        label="Monte Carlo, 200k draws",
    )
    ax.axvline(16, color="grey", ls=":", lw=0.8)
    ax.axvline(512, color="grey", ls=":", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64, 128, 256, 512], [2, 4, 8, 16, 32, 64, 128, 256, 512])
    ax.set_ylim(0, 103)
    ax.set_ylabel("Maximum modal programme agreement (%)")
    ax.set_xlabel("Vocabulary size")
    ax.legend()
    fig.tight_layout()
    save_figure(
        fig,
        out / "normalised-gumbel-bound",
        title="Vocabulary changes attainable Gumbel reliability under unit-variance logit normalisation",
        data=rows,
    )
    fig.savefig(out / "normalised-gumbel-bound.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_json(out / "table.json", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--primary", type=Path, required=True)
    ap.add_argument("--pooled", type=Path, required=True)
    a = ap.parse_args()
    run(a.output, a.primary, a.pooled)


if __name__ == "__main__":
    main()
