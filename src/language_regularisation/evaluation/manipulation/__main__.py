import argparse
import json

from language_regularisation.data.manipulation.manifests import prepare_manifest

from .checkpoints import evaluate_checkpoint
from .collection import calibrate, calibrate_clutter, collect_corpus, collect_planned
from .replay import replay_episode


def main():
    parser = argparse.ArgumentParser(
        description="Physical YAM manifests, calibration, collection and frozen evaluation"
    )
    parser.add_argument("--threads", type=int, default=1)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, required=True)
    for name, default in [
        ("train", 5600),
        ("val-id", 560),
        ("test-id", 560),
        ("test-ood", 80),
        ("ood-hard", 80),
    ]:
        p.add_argument("--" + name, type=int, default=default)
    p = sub.add_parser("calibrate")
    p.add_argument("--output", required=True)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--seed", type=int, default=100000)
    p = sub.add_parser("clutter")
    p.add_argument("--output", required=True)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--seed", type=int, default=700000)
    p.add_argument("--counts", type=int, nargs="+", default=[2, 4, 8])
    p = sub.add_parser("replay")
    p.add_argument("--path", required=True)
    p.add_argument("--no-render", action="store_true")
    p = sub.add_parser("collect")
    p.add_argument("--output", required=True)
    p.add_argument("--attempts", type=int, default=56)
    p.add_argument(
        "--split", choices=["train", "val_id", "test_id", "test_ood", "ood_hard"], default="train"
    )
    p.add_argument("--seed", type=int)
    p.add_argument("--count", type=int)
    p.add_argument("--manifest")
    p = sub.add_parser("collect-parallel")
    p.add_argument("--output", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument(
        "--split", choices=["train", "val_id", "test_id", "test_ood", "ood_hard"], required=True
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--render-threads", type=int, default=4)
    p.add_argument("--resume-from")
    p = sub.add_parser("evaluate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument(
        "--split", choices=["val_id", "test_id", "test_ood", "ood_hard"], default="test_id"
    )
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--consumer-checkpoint")
    p.add_argument("--execution-steps", type=int)
    p.add_argument("--temporal-decay", type=float)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    kw = vars(args)
    command = kw.pop("command")
    import torch

    torch.set_num_threads(kw.pop("threads"))
    if command == "prepare":
        output = kw.pop("output")
        seed = kw.pop("seed")
        result = prepare_manifest(output, kw, seed)
        result = {k: v for k, v in result.items() if k != "splits"}
    elif command == "calibrate":
        result = calibrate(**kw)
    elif command == "clutter":
        result = calibrate_clutter(**kw)
    elif command == "replay":
        result = replay_episode(kw["path"], render=not kw["no_render"])
    elif command == "collect-parallel":
        from .parallel_collection import collect_parallel

        result = collect_parallel(**kw)
    elif command == "evaluate":
        result = evaluate_checkpoint(**kw)
    elif kw["manifest"] is not None:
        result = collect_planned(kw["output"], kw["manifest"], kw["split"])
    else:
        kw.pop("manifest")
        if kw["seed"] is None:
            parser.error(
                "Diagnostic collection requires --seed; scientific collection requires --manifest"
            )
        result = collect_corpus(**kw)
    print(json.dumps({k: v for k, v in result.items() if k != "failures"}, indent=2))


if __name__ == "__main__":
    main()
