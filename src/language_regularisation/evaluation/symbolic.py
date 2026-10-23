"""Exact-output evaluation including episode conjunction and published folds."""

from __future__ import annotations

import time

import torch

from language_regularisation.common.provenance import frozen_values, module_hash
from language_regularisation.data.serialization import TypedSerializer, collate_episodes

from .search import refine_program


def exact_outputs(predictions, targets, pad_id=0):
    """EOS terminates predictions. Exact valid target prefix certifies type/length/values."""
    from language_regularisation.training.core import symbolic_exact_matches

    return symbolic_exact_matches(predictions, targets, pad_id=pad_id, strict=True)


def evaluate_episodes(
    producer, consumer, episodes, *, support_count=1, search_steps=0, batch_size=32, device="cpu"
):
    codec = TypedSerializer()
    rows = []
    calls = 0
    start = time.perf_counter()
    source_hash = module_hash(producer)
    consumer_hash = module_hash(consumer)
    mode = consumer.training
    consumer.eval()
    with frozen_values(producer, detach=True):
        for start_index in range(0, len(episodes), batch_size):
            group = episodes[start_index : start_index + batch_size]
            # One code per task; replicate only for its independent query records.
            first = [type(ep)(ep.id, ep.partition, ep.support, (ep.query[0],)) for ep in group]
            support = collate_episodes(first, support_count)
            sx = support["support_x"].to(device)
            sy = support["support_y"].to(device)
            initial = producer(sx, sy).detached()
            programs = {"hard": initial}
            if search_steps:
                with torch.enable_grad():
                    result = refine_program(
                        consumer, sx, sy, initial, steps=search_steps, pad_id=codec.PAD
                    )
                programs.update(
                    relaxed_search=result.relaxed,
                    hard_projection=result.hard_projection,
                    hard_sample=result.hard_sample,
                )
                calls += result.costs["executor_example_calls"]
            batch = collate_episodes(group, support_count)
            mapping = torch.tensor(
                [i for i, ep in enumerate(group) for _ in ep.query], device=device
            )
            for inference, program in programs.items():
                pred = consumer(batch["query_x"].to(device), program.index(mapping)).argmax(-1)
                match = exact_outputs(pred, batch["query_y"].to(device), codec.PAD).tolist()
                cursor = 0
                for episode in group:
                    values = match[cursor : cursor + len(episode.query)]
                    cursor += len(values)
                    rows.append(
                        {
                            "episode_id": episode.id,
                            "inference": inference,
                            "query_exact": values,
                            "all_query_exact": all(values),
                        }
                    )
                calls += len(mapping)
    consumer.train(mode)
    if module_hash(consumer) != consumer_hash:
        raise RuntimeError("Evaluation changed consumer weights")
    summary = {}
    for inference in sorted({r["inference"] for r in rows}):
        selected = [r for r in rows if r["inference"] == inference]
        flat = [x for r in selected for x in r["query_exact"]]
        summary[inference] = {
            "exact_accuracy": sum(flat) / len(flat),
            "all_query_accuracy": sum(r["all_query_exact"] for r in selected) / len(selected),
        }
    return {
        "summary": summary,
        "episodes": rows,
        "producer_hash": source_hash,
        "consumer_hash": consumer_hash,
        "costs": {
            "executor_example_calls": calls,
            "elapsed_seconds": time.perf_counter() - start,
            "search_steps_per_task": search_steps,
        },
        "support_count": support_count,
    }
