"""Continuous Stage2 decoder-budget control using the unchanged acquisition recorder."""

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

import torch

from experiments.object_selection.data import digest, load
from experiments.object_selection.run import ROOT, producer, request, status
from language_regularisation.common.provenance import module_hash, write_json
from scripts.run_selection_stage2 import measure


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--consumer-seed", type=int, required=True)
    ap.add_argument("--device", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_text())
    if args.consumer_seed not in cfg["consumer_seeds"]:
        raise ValueError("Unregistered consumer seed")
    parent = Path(cfg["parent_run"])
    path = parent / "checkpoint.pt"
    assert digest(path) == cfg["parent_checkpoint_sha256"]
    assert json.loads((parent / "status.json").read_text())["stage"] == "complete"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["config"]["slots"] == saved["config"]["alphabet"] == 4
    assert saved["condition"] == "continuous"
    assert saved["config"].get("score_normalisation") is None
    assert saved["binding"]["dataset_complete_sha256"] == digest(
        Path(cfg["dataset"]) / "complete.json"
    )
    for relative, expected in saved["binding"]["sources"].items():
        assert digest(ROOT / relative) == digest(parent / "sources" / relative) == expected
    binding = request(
        args.output,
        cfg,
        cfg["dataset"],
        "Continuous Stage2: frozen16-value producer; fresh decoder training; ID only",
    )
    for path in (
        Path(__file__).resolve(),
        args.config.resolve(),
        ROOT / "scripts/run_selection_stage2.py",
    ):
        relative = str(path.relative_to(ROOT.resolve()))
        binding["sources"][relative] = digest(path)
        target = args.output / "sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    binding.update(
        consumer_seed=args.consumer_seed,
        device=args.device,
        parent_checkpoint_sha256=cfg["parent_checkpoint_sha256"],
        inherited_joint_costs=saved["training"]["costs"],
    )
    write_json(args.output / "request.json", binding)
    started = time.perf_counter()
    try:
        status(args.output, "loading")
        data = load(cfg["dataset"], args.device, final=False)
        p = producer("continuous", saved["config"], cfg["generator_seed"], args.device)
        p.load_state_dict(saved["producer"])
        assert module_hash(p) == saved["producer_hash"]
        report = measure(
            args.output, p, saved["config"], data, cfg, args.consumer_seed, args.device, binding
        )
        assert digest(parent / "checkpoint.pt") == cfg["parent_checkpoint_sha256"]
        assert all(digest(ROOT / k) == v for k, v in binding["sources"].items())
        status(
            args.output,
            "complete",
            updates=cfg["acquisition_updates"],
            elapsed_seconds=time.perf_counter() - started,
            final_id_accuracy=report["curve"][-1]["exact_accuracy"],
        )
    except BaseException as exc:
        status(
            args.output, "failed_or_interrupted", error=repr(exc), traceback=traceback.format_exc()
        )
        raise


if __name__ == "__main__":
    main()
