"""CPU architecture guard: within-slot symbol names are a coordinate symmetry of D."""

import argparse
import copy
from itertools import product
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.object_selection.data import digest
from experiments.object_selection.model import SelectionConsumer
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import write_json


def audit():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026120351)
        original = SelectionConsumer("learned", 4, 4).eval()
        renamed = copy.deepcopy(original)
        assert isinstance(original.goal[0], nn.Linear) and original.goal[0].in_features == 16
        permutations = torch.tensor([[1, 3, 0, 2], [2, 0, 3, 1], [3, 2, 1, 0], [1, 0, 3, 2]])
        columns = (torch.arange(4)[:, None] * 4 + permutations).flatten()
        with torch.no_grad():
            renamed.goal[0].weight[:, columns] = original.goal[0].weight
        ids = torch.tensor(list(product(range(4), repeat=4)))
        values = F.one_hot(ids, 4).float()
        recoded = torch.zeros_like(values)
        for slot in range(4):
            recoded[:, slot, permutations[slot]] = values[:, slot, :]
        before = original.goal(values.flatten(1))
        after = renamed.goal(recoded.flatten(1))
        torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-6)
        candidates = torch.rand((8, 7, 3, 32, 32), dtype=torch.float32)
        mask = torch.ones((8, 4), dtype=torch.bool)
        mask[0, 2] = False
        a = original(candidates, Program(values[:8], mask))
        b = renamed(candidates, Program(recoded[:8], mask))
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
        target = torch.arange(8) % 7
        F.cross_entropy(a, target).backward()
        F.cross_entropy(b, target).backward()
        for (name, p), (other, q) in zip(original.named_parameters(), renamed.named_parameters()):
            assert name == other
            expected = q.grad[:, columns] if name == "goal.0.weight" else q.grad
            torch.testing.assert_close(p.grad, expected, atol=1e-6, rtol=1e-6)
        return {
            "passed": True,
            "all256_goal_embeddings_match": True,
            "full_candidate_logits_match": True,
            "one_inactive_slot_included": True,
            "all_neural_gradients_match_under_same_coordinate_permutation": True,
            "max_embedding_absolute_error": float((before - after).detach().abs().max()),
            "max_logit_absolute_error": float((a - b).detach().abs().max()),
            "symbol_permutations": permutations.tolist(),
            "scope": "For each slot, z_prime[s,sigma_s(j)]=z[s,j] and W_prime[:,sV+sigma_s(j)]=W[:,sV+j], so W_prime z_prime=Wz. All later D functions are unchanged. This proves a function-class/gradient coordinate symmetry, not identical learning curves for unpermuted same-seed initial weights. Arbitrary whole-message bijections generally are not such input-coordinate permutations. No claim that Hamming distance is the unique relevant notion of organisation.",
        }


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(exist_ok=False, parents=True)
    result = audit()
    result["source_sha256"] = digest(__file__)
    result["consumer_source_sha256"] = digest(
        Path(__file__).resolve().parents[1] / "experiments/object_selection/model.py"
    )
    write_json(a.output / "verification.json", result)


if __name__ == "__main__":
    main()
