"""Run the twelve architecture/channel/regime routes on a diagnostic manifest."""

import argparse
import copy
import sys
from pathlib import Path

import torch
import yaml

from language_regularisation.common.provenance import write_json
from language_regularisation.experiments.symbolic import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root / "configs/symbolic/smoke.yaml").read_text())
    output = Path(args.output)
    output.mkdir(exist_ok=False, parents=True)
    summary = []
    for architecture in ("nli", "neo"):
        for channel in ("discrete", "continuous"):
            for regime in ("joint", "reset", "acquisition"):
                config = copy.deepcopy(base)
                config.update(architecture=architecture, regime=regime)
                config["model"]["channel"] = channel
                name = f"{architecture}-{channel}-{regime}"
                result = train(config, args.data, output / name)
                summary.append({"condition": name, **result})
                write_json(output / "summary.json", summary)
                print(name, "complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
