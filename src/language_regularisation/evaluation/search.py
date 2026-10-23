"""Search changes programs using supports only, never consumer weights or query labels."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash


@dataclass
class SearchResult:
    relaxed: Program
    hard_projection: Program
    hard_sample: Program
    costs: dict


def refine_program(
    consumer, support_x, support_y, initial, *, steps=100, learning_rate=0.1, pad_id=0, seed=0
):
    if steps < 0 or initial.channel != "discrete":
        raise ValueError("Search requires hard initial programs and non-negative steps")
    initial.validate()
    b, s, _ = support_x.shape
    if support_y.shape[:2] != (b, s):
        raise ValueError("Support shape mismatch")
    before = module_hash(consumer)
    mode = consumer.training
    flags = [p.requires_grad for p in consumer.parameters()]
    consumer.eval()
    for p in consumer.parameters():
        p.requires_grad_(False)
    logits = torch.nn.Parameter(initial.values.detach().clone() * 4)
    optimiser = torch.optim.Adam([logits], lr=learning_rate)
    mapping = torch.arange(b, device=support_x.device).repeat_interleave(s)
    start = time.perf_counter()
    try:
        for _ in range(steps):
            optimiser.zero_grad(set_to_none=True)
            program = Program(logits.softmax(-1), initial.mask, "relaxed")
            pred = consumer(support_x.flatten(0, 1), program.index(mapping))
            loss = torch.nn.functional.cross_entropy(
                pred.flatten(0, 1), support_y.flatten(), ignore_index=pad_id
            )
            loss.backward()
            optimiser.step()
        soft = logits.detach().softmax(-1)
        hard = torch.nn.functional.one_hot(soft.argmax(-1), soft.shape[-1]).to(soft)
        rng = torch.Generator(device=soft.device).manual_seed(seed)
        sample = torch.multinomial(soft.flatten(0, 1), 1, generator=rng).reshape(b, -1)
        sampled = torch.nn.functional.one_hot(sample, soft.shape[-1]).to(soft)
        return SearchResult(
            Program(soft, initial.mask.clone(), "relaxed"),
            Program(hard, initial.mask.clone()),
            Program(sampled, initial.mask.clone()),
            {
                "search_steps": steps,
                "executor_example_calls": steps * b * s,
                "support_examples": b * s,
                "elapsed_seconds": time.perf_counter() - start,
                "query_targets_used": 0,
                "consumer_hash": before,
            },
        )
    finally:
        for p, flag in zip(consumer.parameters(), flags):
            p.requires_grad_(flag)
        consumer.train(mode)
        if module_hash(consumer) != before:
            raise RuntimeError("Search mutated consumer weights")
