"""Replay with immutable proposal scores, plus niche-balanced local mutations."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Sample:
    tokens: tuple[int, ...]
    proposal_log_prob: float | None  # None: a mutation with no known proposal density
    origin: str = "fresh"


class Pool:
    def __init__(self):
        self.replay = []
        self.elites = {}

    def previous(self, rng, replay_count, mutation_count, executor, max_length):
        """Early-round shortfalls are filled by fresh samples by the caller."""
        n = min(replay_count, len(self.replay))
        samples = [
            replace(self.replay[i], origin="replay")
            for i in rng.choice(len(self.replay), size=n, replace=False)
        ]
        niches = list(self.elites)
        if niches:
            for _ in range(mutation_count):
                elite = self.elites[niches[int(rng.integers(len(niches)))]]
                parent, _ = elite[int(rng.integers(len(elite)))]
                tokens = list(parent.tokens)
                edit = int(rng.integers(3))
                index = int(rng.integers(len(tokens)))
                token = int(rng.choice(executor.alphabet))
                if edit == 0:
                    tokens[index] = token
                elif edit == 1:
                    tokens.insert(int(rng.integers(len(tokens) + 1)), token)
                elif len(tokens) > 1:
                    tokens.pop(index)
                else:
                    tokens[0] = executor.end_token
                tokens = tokens[:max_length]
                if executor.end_token in tokens:
                    tokens = tokens[: tokens.index(executor.end_token) + 1]
                samples.append(Sample(tuple(tokens), None, "mutation"))
        return samples

    def update(self, samples, executions, rewards):
        for niche, entries in self.elites.items():
            self.elites[niche] = [(sample, score * 0.97) for sample, score in entries]
        for sample, execution, reward in zip(samples, executions, rewards):
            if sample.origin != "replay":
                self.replay.append(sample)
            if reward > 0:
                entries = self.elites.setdefault(execution.niche, [])
                # One archive entry per distinct program; replay remains occurrence-based.
                entries[:] = [(s, r) for s, r in entries if s.tokens != sample.tokens]
                entries.append((sample, float(reward)))
                entries.sort(key=lambda item: item[1], reverse=True)
                del entries[8:]
