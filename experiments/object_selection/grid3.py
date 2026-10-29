"""Generate the separate 27-category, four-OOD-combination selection corpus."""

import argparse
import json
from pathlib import Path

from .data import render_manifest
from .ontology import grid3_definition
from .pair_cover import declare as declare_pair_cover

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/object_selection/grid3_data_v1.json"


def declare(config):
    if config["ontology"] != grid3_definition():
        raise ValueError("Grid3 configuration changes the registered ontology")
    return declare_pair_cover(
        seed=config["seed"],
        views=tuple(config["views"]),
        candidate_count=config["candidate_count"],
        min_fit_labels=config["min_fit_labels"],
        balance_targets=True,
        greedy_restarts=config["greedy_restarts"],
        ontology=config["ontology"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    manifest = declare(config)
    manifest["dataset_config"] = config
    render_manifest(args.output, manifest, workers=args.workers)


if __name__ == "__main__":
    main()
