"""Generate native MLMP higher-order list programs and I/O. No learner code."""

import argparse
import json
import random
import re
import sys
from pathlib import Path

MLMP = Path("/home/ubuntu/vincent-in-georgia/mlmp")
HIGHER = re.compile(r"\((map|filter|fold)\s")
OTHER_HIGHER = re.compile(r"\((mapi|filteri|foldi|count|find|sort|group)\s")
PRIMITIVES = {
    "map",
    "filter",
    "fold",
    "+",
    "-",
    "*",
    "<",
    "==",
    "is_even",
    "length",
    "singleton",
    "reverse",
    "take",
    "drop",
    "concat",
    "cons",
}


def in_scope(source):
    return bool(HIGHER.search(source)) and not OTHER_HIGHER.search(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rule", "synth"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(MLMP))
    args.output.mkdir(parents=True, exist_ok=False)
    if args.stage == "rule":
        from src.data.sampler import RuleIOSampler

        sampler = RuleIOSampler()
        rows = (MLMP / "src/data/rule/functions.txt").read_text().splitlines()
        with (args.output / "examples.jsonl").open("x") as f:
            for i, source in enumerate(rows):
                if in_scope(source):
                    seed = 711000 + i
                    pairs = sampler.sample(source, random.Random(seed))
                    f.write(
                        json.dumps(
                            {
                                "line": i + 1,
                                "source": source,
                                "seed": seed,
                                "pairs": pairs,
                                "status": "ok" if len(pairs) >= 4 else "insufficient_pairs",
                            }
                        )
                        + "\n"
                    )
    else:
        from src.lang.grammar import DefaultGrammar
        from src.lang.synthesis.pipeline import synthesise_corpus

        synthesise_corpus(
            grammar=DefaultGrammar.subset(PRIMITIVES),
            enum_max_size=8,
            enum_target_programs=24000,
            enum_output_type="list[int]",
            rl_max_depth=10,
            rl_target_programs=600,
            rl_expand_target=24000,
            rl_max_iterations=2400,
            rl_checkpoint_interval=200,
            warmstart_epochs=1,
            output_dir=str(args.output),
            seed=711024,
        )


if __name__ == "__main__":
    main()
