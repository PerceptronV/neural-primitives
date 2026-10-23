"""Finite-function, unlimited-new-instance Seq-v1 episodes."""

import random
from collections import defaultdict

from ..base import Episode, EpisodeSource, EvaluatorRecord, Pair
from ..randomness import seed_for
from .semantics import LENGTH, MODULUS, enumerate_normal_forms, order_sensitive, rotation


class SequenceSource(EpisodeSource):
    domain = "sequence"

    def __init__(self, experiment):
        if experiment not in ("SHIFT-L", "SHIFT-P", "COMPOSE"):
            raise ValueError(f"Unknown Seq-v1 split {experiment!r}.")
        self.experiment = experiment
        self._buckets = defaultdict(list)
        if experiment == "COMPOSE":
            for function, (depth, _) in enumerate_normal_forms().items():
                self._buckets[depth].append(function)

    def candidates(self, partition, shard=0):
        if partition == "test_published":
            raise ValueError("Seq-v1 has no published test set.")
        ood = partition == "test_ood"
        index = 0
        while True:
            rng = random.Random(seed_for(self.domain, self.experiment, partition, shard, index))
            if self.experiment == "COMPOSE":
                depth = (2 + index % 3) if ood else 1
                pool = self._buckets[depth]
                # Uniform function sampling inside depth buckets (not expression sampling).
                function = pool[rng.randrange(len(pool))]
                _, witness = enumerate_normal_forms()[function]
            else:
                if self.experiment == "SHIFT-L":
                    shifts = list(range(6, 11)) if ood else list(range(1, 6))
                else:
                    shifts = [1, 2, 3] if ood else [7, 8, 9]
                shift = shifts[index % len(shifts)]
                function = rotation(shift)
                depth, witness = (1, (f"R{shift}",)) if shift <= 9 else (2, ("R5", "R5"))
            inputs = []
            while len(inputs) < 6:
                x = tuple(rng.randrange(MODULUS) for _ in range(LENGTH))
                if x not in inputs:
                    inputs.append(x)
            # Permutation is sampled before outputs are evaluated.
            rng.shuffle(inputs)
            pairs = tuple(Pair((x,), function(x)) for x in inputs)
            identifier = f"sequence/{self.experiment}/{partition}/{shard}/{index}"
            episode = Episode(identifier, partition, pairs[:3], pairs[3:])
            sensitive = order_sensitive(witness) if self.experiment == "COMPOSE" else False
            metadata = EvaluatorRecord(
                identifier,
                function.identifier,
                {
                    "minimum_depth": depth,
                    "witness": witness,
                    "order_sensitive": sensitive,
                    "seed": seed_for(self.domain, self.experiment, partition, shard, index),
                },
            )
            yield episode, metadata
            index += 1
