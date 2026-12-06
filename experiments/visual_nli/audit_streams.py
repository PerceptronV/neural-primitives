"""Independently compare saved sampling/noise states across all matched endpoints."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from experiments.object_selection.data import digest
from experiments.visual_nli.run import read
from language_regularisation.common.provenance import write_json


def tensor_hash(value):
    return hashlib.sha256(torch.as_tensor(value).cpu().numpy().tobytes()).hexdigest()


def audit(roots, output):
    per_seed = {}
    records = []
    for root in roots:
        cfg = read(root / "config.json")
        for seed in cfg["seeds"]:
            for mode in cfg["modes"]:
                dest = root / "models" / f"{mode}-seed{seed}"
                summary = read(dest / "summary.json")
                assert summary["updates"] == cfg["updates"] == 24000
                for step in range(0, 24001, 2000):
                    path = dest / f"checkpoint-{step}.pt"
                    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                    assert checkpoint["updates"] == step
                    sampler = checkpoint["sampler"]
                    state = {
                        "noise_rng_sha256": tensor_hash(checkpoint["noise_rng"]),
                        "sampler_order_sha256": tensor_hash(sampler["order"]),
                        "sampler_rng_sha256": tensor_hash(sampler["rng"]),
                        "sampler_offset": sampler["offset"],
                        "completed_order_sha256": checkpoint["order_sha256"],
                        "first64_noise_sha256": checkpoint["noise_sha256"],
                    }
                    key = seed, step
                    if key in per_seed:
                        assert state == per_seed[key], (root, mode, key)
                    else:
                        per_seed[key] = state
                    if step:
                        adam_steps = {
                            int(v["step"]) for v in checkpoint["optimiser"]["state"].values()
                        }
                        assert adam_steps == {step}
                    records.append(
                        {
                            "run": str(root),
                            "mode": mode,
                            "seed": seed,
                            "step": step,
                            "checkpoint_sha256": digest(path),
                            **state,
                        }
                    )
    assert len(records) == 18 * 13
    write_json(
        output,
        {
            "passed": True,
            "models": 18,
            "checkpoints": len(records),
            "records": records,
            "scope": "All six architecture/channel settings within each seed share exact saved dedicated noise-generator state and sampler state at every 2k updates, identical full training order hashes, and first64 noise hashes. Fixed-shaped draws and unchanged noise-ordering source establish paired streams; this does not assert equal floating-point trajectories or equal compute.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    audit(a.roots, a.output)
