"""Additional native training bank generation. Keep held-out source sets fixed."""

import argparse
import sys
from pathlib import Path

from .mlmp_data import MLMP, PRIMITIVES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=("mlmp", "brainfuck"))
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    if a.domain == "brainfuck":
        from experiments.brainfuck_nli.synthesis import generate

        generate(a.output, 4096, a.seed, 409600, 10)
    else:
        sys.path.insert(0, str(MLMP))
        from src.lang.grammar import DefaultGrammar
        from src.lang.synthesis.pipeline import synthesise_corpus

        a.output.mkdir(exist_ok=False)
        synthesise_corpus(
            grammar=DefaultGrammar.subset(PRIMITIVES),
            enum_max_size=8,
            enum_target_programs=24000,
            enum_output_type="list[int]",
            rl_max_depth=10,
            rl_target_programs=1600,
            rl_expand_target=60000,
            rl_max_iterations=4800,
            rl_checkpoint_interval=200,
            warmstart_epochs=1,
            output_dir=str(a.output),
            seed=a.seed,
        )


if __name__ == "__main__":
    main()
