"""Exact-recipe NLI probe replay and paired, held-out four-step D acquisition."""

import argparse
import copy
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.nli_paper_control.model import make_pair, set_temperatures
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.models.symbolic.shared.consumers import CategoricalConsumer

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "scripts/talk_nli_meta_probe.py"
    prior = ROOT / "runs/seven-minute-nli-meta-20261203-v1"
    text = source.read_text()
    marker = "    assert module_hash(resident)==checkpoint['consumer_hash']"
    assert text.count(marker) == 1
    instrumented = text.replace(
        marker,
        marker
        + "\n    torch.save(dict(generator=g.state_dict(), generator_hash=module_hash(g), config=cfg, optimiser=optimiser.state_dict()), dest/'final-generator.pt')",
    )
    (out / "original-probe.py.txt").write_text(text)
    (out / "save-only-instrumented-probe.py.txt").write_text(instrumented)
    seeds = list(range(917000, 917016))
    val_rng = np.random.default_rng(20261203400)
    val_indices = val_rng.choice(5000, size=128, replace=False)
    train_indices = {
        seed: np.random.default_rng(seed).integers(1800000, size=(4, 8)).tolist() for seed in seeds
    }
    write_json(
        out / "protocol.json",
        {
            "stage": "registered_before_replay_or_acquisition",
            "original_probe_sha256": digest(source),
            "source_checkpoint": "runs/nli-4x512-gen01-int05-20261117-v1/training/best-id-diagnostic.pt",
            "consumer_seeds": seeds,
            "train_indices": train_indices,
            "val_indices": val_indices.tolist(),
            "inner_updates": 4,
            "inner_lr": 0.01,
            "inner_batch": 8,
            "evaluation": "No Gumbel; hard programs, soft states; support first3, query fourth only",
            "scope": "Adaptive diagnostic: one pretrained G, two outer RNG streams,16 held-out paired D; fixed random128 val episodes, no evaluator labels used in acquisition; no seed/example/endpoint selection.",
            "runtime": {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "python": platform.python_version(),
                "pid": os.getpid(),
            },
        },
    )
    namespace = {"__file__": str(source), "__name__": "_save_only_replay"}
    exec(compile(instrumented, str(source), "exec"), namespace)  # noqa: S102 - checksum-recorded local recipe, save-only instrumentation
    replays = []
    start = time.time()
    for i in [0, 1]:
        saved = json.loads((prior / f"seed{i}/summary.json").read_text())
        write_json(
            out / "status.json", {"stage": "replay", "stream": i, "elapsed": time.time() - start}
        )
        namespace["main"](saved["seed"], args.device, out / f"replay{i}")
        replay = json.loads((out / f"replay{i}/summary.json").read_text())
        previous_records = json.loads((prior / f"seed{i}/results.json").read_text())
        new_records = json.loads((out / f"replay{i}/results.json").read_text())
        audit = {
            "stream": i,
            "seed": saved["seed"],
            "records_exact": previous_records == new_records,
            "summary_exact": saved == replay,
            "final_hash_exact": saved["final_generator"] == replay["final_generator"],
            "maximum_loss_difference": max(
                abs(a["loss"] - b["loss"]) for a, b in zip(saved["history"], replay["history"])
            ),
            "maximum_gradient_difference": max(
                abs(a["gradient"] - b["gradient"])
                for a, b in zip(saved["history"], replay["history"])
            ),
        }
        replays.append(audit)
        write_json(out / "replay-audit.json", replays)
        assert audit["records_exact"] and audit["summary_exact"] and audit["final_hash_exact"], (
            audit
        )
    model_dir = ROOT / "runs/nli-4x512-gen01-int05-20261117-v1/training"
    cfg = json.loads((model_dir / "config.json").read_text())
    original = torch.load(
        model_dir / "best-id-diagnostic.pt", map_location="cpu", weights_only=False
    )
    generators = []
    for condition in ["original", "meta0", "meta1"]:
        g, d = make_pair(SymbolicConfig(**cfg["model"]), cfg["annealing"])
        state = (
            original["producer"]
            if condition == "original"
            else torch.load(
                out / f"replay{condition[-1]}/final-generator.pt",
                map_location="cpu",
                weights_only=False,
            )["generator"]
        )
        g.load_state_dict(state)
        g.to(args.device).eval()
        set_temperatures(g, d, cfg["annealing"], 63000)
        generators.append((condition, g))
    data_dir = ROOT / "runs/nli-paper-control-20261103-v1/dataset"
    data = {
        part: [np.load(data_dir / f"{part}.{side}.npy", mmap_mode="r") for side in ["x", "y"]]
        for part in ["train_fit", "val_id"]
    }

    def batch(part, indices):
        return [
            torch.as_tensor(a[indices].astype("int64") + 1, device=args.device) for a in data[part]
        ]

    def hard(g, x, y):
        with torch.no_grad():
            z = g(x[:, :3], y[:, :3])
            values = F.one_hot(z.values.argmax(-1), 512).to(z.values)
        return Program(values, z.mask, z.channel)

    vx, vy = batch("val_id", val_indices)
    cached_val = {name: hard(g, vx, vy) for name, g in generators}
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        template = CategoricalConsumer(d.config).to(args.device).eval()
        initial_hash = module_hash(template)
        batches = [batch("train_fit", idx) for idx in train_indices[seed]]
        for name, g in generators:
            reader = copy.deepcopy(template)
            assert module_hash(reader) == initial_hash
            optimiser = torch.optim.SGD(reader.parameters(), lr=0.01)
            records = []
            for age in [0, 4]:
                if age:
                    for x, y in batches:
                        z = hard(g, x, y)
                        with sdpa_kernel(SDPBackend.MATH):
                            pred = reader(x[:, 3], z)
                            loss = F.nll_loss(pred.flatten(0, 1), y[:, 3].flatten())
                            optimiser.zero_grad(set_to_none=True)
                            loss.backward()
                            optimiser.step()
                with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                    pred = reader(vx[:, 3], cached_val[name])
                    nll = F.nll_loss(
                        pred.flatten(0, 1), vy[:, 3].flatten(), reduction="none"
                    ).reshape(128, 20)
                    predictions = pred.argmax(-1)
                    np.savez_compressed(
                        out / f"{name}-{seed}-{age}.npz",
                        predicted=predictions.cpu().numpy(),
                        target=vy[:, 3].cpu().numpy(),
                        nll=nll.cpu().numpy(),
                    )
                    row = {
                        "condition": name,
                        "seed": seed,
                        "updates": age,
                        "initial_consumer_hash": initial_hash,
                        "nll": float(nll.double().mean()),
                        "token_accuracy": float((predictions == vy[:, 3]).double().mean()),
                        "query_accuracy": float((predictions == vy[:, 3]).all(1).double().mean()),
                    }
                    rows.append(row)
                    records.append(row)
            write_json(out / "metrics.json", rows)
        write_json(
            out / "status.json",
            {
                "stage": "acquisition",
                "completed_seeds": seed - seeds[0] + 1,
                "elapsed": time.time() - start,
            },
        )
    contrasts = []
    for name in ["meta0", "meta1"]:
        effects = []
        for seed in seeds:
            selected = {(r["condition"], r["updates"]): r for r in rows if r["seed"] == seed}
            orig, meta = selected["original", 4], selected[name, 4]
            effects.append(
                {
                    "seed": seed,
                    "nll_difference": meta["nll"] - orig["nll"],
                    "token_accuracy_pp": 100 * (meta["token_accuracy"] - orig["token_accuracy"]),
                    "query_accuracy_pp": 100 * (meta["query_accuracy"] - orig["query_accuracy"]),
                    "extra_nll_improvement": (selected[name, 0]["nll"] - meta["nll"])
                    - (selected["original", 0]["nll"] - orig["nll"]),
                }
            )
        contrasts.append(
            {
                "condition": name,
                "paired": effects,
                "mean": {
                    k: float(np.mean([e[k] for e in effects])) for k in effects[0] if k != "seed"
                },
                "nll_better_count": sum(e["nll_difference"] < 0 for e in effects),
            }
        )
    write_json(
        out / "summary.json",
        {
            "passed": True,
            "replay_audits": replays,
            "contrasts": contrasts,
            "elapsed": time.time() - start,
            "source_sha256": digest(__file__),
            "scope": "Four SGD steps/32 train examples,128 shared val episodes;16 fresh-D initialisations conditional on one original G and two outer streams. Exact-query accuracy may be zero at this horizon. No acquisition generalisation claim beyond this finite diagnostic.",
        },
    )
    write_json(out / "status.json", {"stage": "complete", "elapsed": time.time() - start})


if __name__ == "__main__":
    main()
