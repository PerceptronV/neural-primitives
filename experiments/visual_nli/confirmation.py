"""Independent, nuisance-matched MuJoCo image confirmation; evaluation only."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.object_selection.data import digest
from experiments.visual_nli.model import Generator, Interpreter
from experiments.visual_nli.run import evaluate, read, temperatures, verify_binding
from language_regularisation.common.provenance import module_hash, seed_for, write_json

SEED = 2026120309


def render(item):
    from language_regularisation.data.manipulation.categories import Category
    from language_regularisation.environments.manipulation.rendering import render_exemplar

    category, seed = item
    return render_exemplar(Category(*category), seed)


def generate(out, cfg):
    out.mkdir(parents=True, exist_ok=False)
    original = read(Path(cfg["dataset"]) / "manifest.json")
    base = read(Path(cfg["evaluation_source"]) / "bidirectional.json")
    images = []
    lookup = {}
    for role in ("goal", "candidate"):
        for cat in product(range(4), repeat=3):
            for view in range(8):
                lookup[(role, cat, view)] = len(images)
                images.append(
                    {
                        "id": f"confirmation/{role}/{cat}/{view}",
                        "role": role,
                        "category": list(cat),
                        "view": view,
                        "seed": seed_for("visual-nli-confirmation", SEED, role, view),
                    }
                )
    rows = []

    def mapped(i):
        r = original["images"][i]
        parts = r["id"].split("/")
        return lookup[parts[1], tuple(r["category"]), int(parts[-1])]

    for r in base:
        row = {
            **r,
            "id": "confirmation/" + r["id"],
            "goal": mapped(r["goal"]),
            "candidates": [mapped(i) for i in r["candidates"]],
        }
        assert (
            images[row["goal"]]["category"] == images[row["candidates"][row["target"]]]["category"]
        )
        rows.append(row)
    write_json(
        out / "manifest.json",
        {
            "schema": "visual-nli-nuisance-confirmation-v1",
            "seed": SEED,
            "images": images,
            "rows": rows,
            "source_data_complete_sha256": digest(Path(cfg["dataset"]) / "complete.json"),
            "source_evaluation_sha256": digest(
                Path(cfg["evaluation_source"]) / "bidirectional.json"
            ),
            "note": "Seeds intentionally repeat across categories within role/view; goal/candidate seeds independent; no training data or fitting. New images, same eight held-out category combinations.",
        },
    )
    bank = np.lib.format.open_memmap(
        out / "images.npy", mode="w+", dtype=np.uint8, shape=(len(images), 128, 128, 3)
    )
    started = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn")) as pool:
            for i, rgb in enumerate(
                pool.map(render, [(r["category"], r["seed"]) for r in images], chunksize=8)
            ):
                bank[i] = rgb
                if (i + 1) % 64 == 0:
                    write_json(
                        out / "status.json",
                        {
                            "stage": "rendering",
                            "completed": i + 1,
                            "total": len(images),
                            "elapsed_seconds": time.perf_counter() - started,
                        },
                    )
        bank.flush()
        del bank
        write_json(
            out / "complete.json",
            {
                "images": len(images),
                "records": len(rows),
                "manifest_sha256": digest(out / "manifest.json"),
                "images_sha256": digest(out / "images.npy"),
                "elapsed_seconds": time.perf_counter() - started,
                "renderer_source_sha256": digest(
                    Path(__file__).resolve().parents[2]
                    / "src/language_regularisation/environments/manipulation/rendering.py"
                ),
            },
        )
        write_json(out / "status.json", {"stage": "complete", "images": len(images)})
    except BaseException:
        write_json(
            out / "status.json", {"stage": "failed", "completed": i if "i" in locals() else 0}
        )
        raise


def assess(root, bankdir, device):
    cfg, _ = verify_binding(root)
    complete = read(bankdir / "complete.json")
    assert (
        digest(bankdir / "images.npy") == complete["images_sha256"]
        and digest(bankdir / "manifest.json") == complete["manifest_sha256"]
    )
    m = read(bankdir / "manifest.json")
    bank = torch.from_numpy(np.load(bankdir / "images.npy")).permute(0, 3, 1, 2).to(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = {}
    for seed in cfg["seeds"]:
        for mode in cfg["modes"]:
            dest = root / "models" / f"{mode}-seed{seed}"
            saved = torch.load(
                dest / f"checkpoint-{cfg['updates']}.pt", map_location="cpu", weights_only=False
            )
            g = Generator(seed, cfg["slots"], cfg["vocabulary"]).to(device)
            d = Interpreter(mode, seed, cfg["slots"], cfg["vocabulary"]).to(device)
            g.load_state_dict(saved["generator"])
            d.load_state_dict(saved["interpreter"])
            tau = temperatures(cfg, cfg["updates"])
            metrics, arrays = evaluate(g, d, bank, m["rows"], *tau, device, controls=True)
            assert (
                module_hash(g) == saved["generator_hash"]
                and module_hash(d) == saved["interpreter_hash"]
            )
            np.savez_compressed(dest / "confirmation.npz", **arrays)
            write_json(dest / "confirmation.json", metrics)
            results[f"{mode}-seed{seed}"] = metrics
    write_json(
        root / "confirmation-summary.json",
        {
            "results": results,
            "bank_manifest_sha256": complete["manifest_sha256"],
            "bank_images_sha256": complete["images_sha256"],
            "all_fixed_final_models": True,
            "model_updates": 0,
            "fitting": False,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["generate", "assess"])
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.command == "generate":
        generate(a.output, read(a.config))
    else:
        assess(a.run, a.output, a.device)


if __name__ == "__main__":
    main()
