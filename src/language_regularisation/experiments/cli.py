"""Explicit entry points; no full scientific campaign runs as an installation side effect."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from language_regularisation.common.provenance import write_json


def _config(path):
    result = yaml.safe_load(Path(path).read_text())
    if not isinstance(result, dict):
        raise TypeError("Configuration must be a mapping")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="language-regularisation")
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="CPU intra-operation threads; recorded by run command",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser(
        "generate", help="Build final manifests first, then audited training data"
    )
    data.add_argument("--domain", choices=["sequence", "deepcoder"], required=True)
    data.add_argument("--split", required=True)
    data.add_argument("--output", required=True)
    data.add_argument("--diagnostic-episodes", type=int)
    data.add_argument("--workers", type=int, default=1)
    data.add_argument("--programs-per-search", type=int, default=16)
    data.add_argument("--published-dir")
    data.add_argument("--auxiliary-unseen-source", action="store_true")
    for command in ["train", "acquire", "train-direct", "evaluate-direct", "train-original"]:
        p = sub.add_parser(command)
        p.add_argument("--config", required=True)
        p.add_argument("--data", required=True)
        p.add_argument("--output", required=True)
        if command in {"acquire", "evaluate-direct"}:
            p.add_argument("--checkpoint", required=True)
            p.add_argument(
                "--final",
                action="store_true",
                help="Use sealed final data and independent final learners; never for tuning",
            )
    p = sub.add_parser(
        "evaluate", help="Exact symbolic execution with optional support-only search"
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--consumer-checkpoint")
    p.add_argument(
        "--partition", choices=["val_id", "test_id", "test_ood", "test_published"], default="val_id"
    )
    p.add_argument("--support-count", type=int, default=1)
    p.add_argument("--search-steps", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser(
        "train-manipulation",
        help="Train goal-conditioned ACT from separately collected scene families",
    )
    p.add_argument("--config", required=True)
    p.add_argument("--train-data", required=True)
    p.add_argument("--validation-data", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser(
        "train-manipulation-competence", help="Scheduled compact ACT; validate once at the end"
    )
    p.add_argument("--config", required=True)
    p.add_argument("--train-data", required=True)
    p.add_argument("--validation-data", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser(
        "acquire-manipulation",
        help="Fresh ACT policies with action-loss and physical learning curves",
    )
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--train-data", required=True)
    p.add_argument("--validation-data", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--final", action="store_true")
    p = sub.add_parser(
        "pretrain-representation",
        help="Fit an unsupervised exemplar VQ representation on train_fit only",
    )
    p.add_argument("--config", required=True)
    p.add_argument("--train-data", required=True)
    p.add_argument("--validation-data", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser(
        "preflight", help="Measure one exact acquisition update in a resource-bounded subprocess"
    )
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--memory-mib", type=float, default=4096)
    p.add_argument("--wall-seconds", type=float, default=120)
    p = sub.add_parser(
        "intervene", help="Paired fresh acquisition under declared symbolic code interventions"
    )
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--final", action="store_true")
    p = sub.add_parser(
        "intervene-manipulation", help="Physical resident or fresh-acquisition code interventions"
    )
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--train-data", required=True)
    p.add_argument("--validation-data", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("matrix", help="Write the complete core run allocation without launching it")
    p.add_argument("--output", required=True)
    p = sub.add_parser("plot", help="Learning curves with CSV and titled/untitled vector PDFs")
    p.add_argument("--acquisition", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--metric", default="exact_accuracy")
    args = parser.parse_args(argv)
    import torch

    torch.set_num_threads(args.threads)
    if args.command == "generate":
        from language_regularisation.data.deepcoder.generator import DeepCoderSource
        from language_regularisation.data.manifests import DEFAULT_COUNTS, generate_manifest
        from language_regularisation.data.sequence.generator import SequenceSource

        source = (
            SequenceSource(args.split)
            if args.domain == "sequence"
            else DeepCoderSource(
                args.split, workers=args.workers, programs_per_search=args.programs_per_search
            )
        )
        counts = None
        if args.diagnostic_episodes is not None:
            counts = {k: args.diagnostic_episodes for k in DEFAULT_COUNTS[args.domain]}
            if args.domain == "deepcoder" and args.split == "NONE":
                counts.pop("test_ood")
        result = generate_manifest(
            source,
            args.output,
            counts,
            published_dir=args.published_dir,
            diagnostic=args.diagnostic_episodes is not None,
            auxiliary_unseen_source=args.auxiliary_unseen_source,
        )
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in ["status", "domain", "experiment", "accepted_counts", "diagnostic"]
                },
                indent=2,
            )
        )
    elif args.command == "train":
        from .symbolic import train

        config = _config(args.config)
        config["cpu_threads"] = args.threads
        print(json.dumps(train(config, args.data, args.output), indent=2))
    elif args.command == "acquire":
        from .symbolic import acquisition_evaluation

        print(
            json.dumps(
                acquisition_evaluation(
                    args.checkpoint, args.data, args.output, _config(args.config), final=args.final
                ),
                indent=2,
            )
        )
    elif args.command == "train-direct":
        from .direct import train

        print(json.dumps(train(_config(args.config), args.data, args.output), indent=2))
    elif args.command == "evaluate-direct":
        from .direct import evaluate

        print(
            json.dumps(
                evaluate(
                    args.checkpoint, args.data, args.output, _config(args.config), final=args.final
                ),
                indent=2,
            )
        )
    elif args.command == "train-original":
        from .original_controls import train

        print(json.dumps(train(_config(args.config), args.data, args.output), indent=2))
    elif args.command == "evaluate":
        from .inference import evaluate_checkpoint

        print(
            json.dumps(
                evaluate_checkpoint(
                    args.checkpoint,
                    args.data,
                    args.output,
                    args.partition,
                    consumer_checkpoint=args.consumer_checkpoint,
                    support_count=args.support_count,
                    search_steps=args.search_steps,
                    device=args.device,
                ),
                indent=2,
            )
        )
    elif args.command == "train-manipulation":
        from .manipulation import train_manipulation

        print(
            json.dumps(
                train_manipulation(
                    _config(args.config), args.train_data, args.validation_data, args.output
                ),
                indent=2,
            )
        )
    elif args.command == "train-manipulation-competence":
        from .competence import train_competence

        print(
            json.dumps(
                train_competence(
                    _config(args.config), args.train_data, args.validation_data, args.output
                ),
                indent=2,
            )
        )
    elif args.command == "acquire-manipulation":
        from .manipulation import acquisition_evaluation

        print(
            json.dumps(
                acquisition_evaluation(
                    args.checkpoint,
                    args.train_data,
                    args.validation_data,
                    args.manifest,
                    args.output,
                    _config(args.config),
                    final=args.final,
                ),
                indent=2,
            )
        )
    elif args.command == "pretrain-representation":
        from .representation import train

        print(
            json.dumps(
                train(_config(args.config), args.train_data, args.validation_data, args.output),
                indent=2,
            )
        )
    elif args.command == "preflight":
        from .preflight import resource_preflight

        print(
            json.dumps(
                resource_preflight(
                    _config(args.config),
                    args.data,
                    args.output,
                    memory_mib=args.memory_mib,
                    wall_seconds=args.wall_seconds,
                    threads=args.threads,
                ),
                indent=2,
            )
        )
    elif args.command == "intervene":
        from .interventions import symbolic

        print(
            json.dumps(
                symbolic(
                    args.checkpoint, args.data, args.output, _config(args.config), final=args.final
                ),
                indent=2,
            )
        )
    elif args.command == "intervene-manipulation":
        from .interventions import physical

        print(
            json.dumps(
                physical(
                    args.checkpoint,
                    args.manifest,
                    args.train_data,
                    args.validation_data,
                    args.output,
                    _config(args.config),
                ),
                indent=2,
            )
        )
    elif args.command == "matrix":
        from .matrix import core_matrix

        write_json(args.output, core_matrix())
        print(args.output)
    elif args.command == "plot":
        from language_regularisation.analysis.curves import plot_acquisition

        print(plot_acquisition(args.acquisition, args.output, args.metric))


if __name__ == "__main__":
    main()
