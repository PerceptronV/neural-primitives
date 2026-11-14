"""Run an explicitly requested experiment in a new output directory."""

import argparse
import hashlib
import json
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import torch

from .executor import Brainfuck
from .train import Config, SelfPlay


def run(config, output, device="cpu"):
    training = Config(**config["training"])
    executor = Brainfuck(**config.get("executor", {}))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    sources = sorted(Path(__file__).parent.glob("*.py")) + [
        root / "experiments/discrete_lm/model.py"
    ]
    hashes = {}
    for source in sources:
        relative = source.relative_to(root)
        data = source.read_bytes()
        destination = output / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        hashes[str(relative)] = hashlib.sha256(data).hexdigest()
    request = {
        "model": config["model"],
        "training": asdict(training),
        "executor": asdict(executor),
        "executor_class": "Brainfuck",
        "device": device,
        "torch_version": torch.__version__,
        "source_sha256": hashes,
    }
    (output / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    completed = 0
    try:
        trainer = SelfPlay(config["model"], training, executor, output / "history", device)
        with (
            (output / "metrics.jsonl").open("x") as metrics_file,
            (output / "programs.jsonl").open("x") as programs_file,
        ):
            for _ in range(training.rounds):
                if trainer.device.type == "cuda":
                    torch.cuda.synchronize(trainer.device)
                start = time.monotonic()
                metrics, programs = trainer.step()
                if trainer.device.type == "cuda":
                    torch.cuda.synchronize(trainer.device)
                metrics["seconds"] = time.monotonic() - start
                metrics_file.write(json.dumps(metrics, allow_nan=False) + "\n")
                programs_file.write(
                    json.dumps({"round": metrics["round"], "programs": programs}, allow_nan=False)
                    + "\n"
                )
                metrics_file.flush()
                programs_file.flush()
                completed = trainer.round
                print(json.dumps(metrics, allow_nan=False), flush=True)
        trainer.save(output / "checkpoint.pt")
        status = {"status": "complete", "completed_rounds": completed}
    except BaseException:
        status = {
            "status": "failed_or_interrupted",
            "completed_rounds": completed,
            "traceback": traceback.format_exc(),
        }
        (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        raise
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.output, args.device)


if __name__ == "__main__":
    main()
