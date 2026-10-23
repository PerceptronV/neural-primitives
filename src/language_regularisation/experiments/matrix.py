"""The full crossed core programme, without substituting smoke-sized budgets."""

from itertools import product

from language_regularisation.common.provenance import seed_for


def core_matrix():
    splits = {
        "sequence": ["SHIFT-L", "SHIFT-P", "COMPOSE"],
        "deepcoder": [
            "NONE",
            "LENGTH_GENERALIZATION",
            "COMPOSE_DIFFERENT_CONCEPTS",
            "SWITCH_CONCEPT_ORDER",
            "COMPOSE_NEW_OP",
            "ADD_OP_FUNCTIONALITY",
        ],
    }
    cells = []
    for domain, experiments in splits.items():
        for split, architecture, channel, regime, seed in product(
            experiments,
            ["nli", "neo"],
            ["discrete", "continuous"],
            ["joint", "reset", "acquisition"],
            range(5),
        ):
            cells.append(
                {
                    "domain": domain,
                    "split": split,
                    "architecture": architecture,
                    "channel": channel,
                    "regime": regime,
                    "seed": seed,
                    "supports": 1,
                    "workspace": "matched",
                    "phase": "core",
                    "fresh_consumer_seeds": [seed_for("final-consumer", i) for i in range(10)],
                }
            )
    manipulation = []
    for vocab, length, channel, regime, seed in product(
        [4, 8, 16],
        [3, 4, 6],
        ["discrete", "continuous"],
        ["joint", "reset", "acquisition"],
        range(5),
    ):
        manipulation.append(
            {
                "domain": "manipulation",
                "alphabet": vocab,
                "length": length,
                "channel": channel,
                "regime": regime,
                "seed": seed,
                "requires": "physical expert and resident competence gates",
            }
        )
    return {
        "version": "benchmark-v1",
        "symbolic": cells,
        "manipulation": manipulation,
        "supplementary": [
            "three-support evidence",
            "whole-code consumer",
            "categorical-state NLI",
            "original objectives",
            "published DeepCoder folds",
            "support-only search",
            "nested sample budgets",
            "architecture transfer",
            "code interventions",
        ],
        "later_extensions": [
            "N8/E8 novel-mechanism acquisition",
            "NEO rendering/cross-modality",
            "population and EMA variants",
            "DAgger",
        ],
        "warm_start": "declare and match costs; no automatic inheritance between stages",
    }
