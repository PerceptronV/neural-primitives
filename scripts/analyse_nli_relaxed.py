"""Evaluate soft NLI messages without mistaking their argmax for the actual channel."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.experiments.io import load_records, new_run, read_manifest, verify_file
from language_regularisation.models.symbolic import SymbolicConfig, make_consumer, make_producer
from language_regularisation.training.core import stop_at_eos, symbolic_exact_matches
from scripts.analyse_nli_abstractions import ROOT, csv_rows, episode_summary, sha


def intervene(values, condition, seed):
    result = values.clone()
    channel = "relaxed"
    if condition == "hard_projection":
        result = F.one_hot(result.argmax(-1), result.shape[-1]).to(result)
        channel = "discrete"
    elif condition == "no_code":
        result.zero_()
        result[..., 0] = 1
    elif condition == "shuffled":
        order = torch.randperm(len(result), generator=torch.Generator().manual_seed(seed))
        result = result[order.to(result.device)]
    elif condition != "identity":
        raise ValueError(condition)
    return Program(result, torch.ones(result.shape[:2], dtype=torch.bool, device=result.device), channel)


@torch.no_grad()
def score(producer, consumer, data, partition, out, seed, device, prefix=""):
    records = load_records(data, partition, 3)
    pieces = []
    for start in range(0, len(records), 128):
        batch = records.batch(slice(start, start + 128), device)
        pieces.append(producer.export(batch["support_x"], batch["support_y"]).values.cpu())
    values = torch.cat(pieces)
    np.savez_compressed(out / f"{prefix}{partition}-evidence.npz", values=values.numpy(),
                        **{k: v.numpy().astype(np.int16) for k, v in records.tensors.items()})
    write_json(out / f"{prefix}{partition}-identities.json", list(records.record_ids))
    metadata = {r["id"]: r["attributes"] for r in map(json.loads, (data / f"{partition}.metadata.jsonl").read_text().splitlines())}
    rows, summaries, identity_correct = [], {}, None
    for condition in ("identity", "hard_projection", "no_code", "shuffled"):
        program = intervene(values, condition, seed)
        predictions = []
        for start in range(0, len(records), 128):
            p = Program(program.values[start:start + 128].to(device), program.mask[start:start + 128].to(device), program.channel)
            x = records.tensors["query_x"][start:start + 128].to(device)
            predictions.append(consumer(x, p).argmax(-1).cpu())
        predictions = torch.cat(predictions)
        correct = symbolic_exact_matches(predictions, records.tensors["query_y"]).numpy()
        summaries[condition] = episode_summary(records.record_ids, correct, seed)
        targets = records.tensors["query_y"]
        mask = targets.ne(0)
        summaries[condition]["token_accuracy_excluding_padding"] = float((predictions.eq(targets) & mask).sum() / mask.sum())
        # Complete canonical list syntax requires three delimiters in the declared locations.
        ended = stop_at_eos(predictions)
        summaries[condition]["correct_length_and_delimiters"] = float(
            (ended[:, 0].eq(3) & ended[:, 21].eq(4) & ended[:, 22].eq(1)
             & ended[:, 23:].eq(0).all(1) & ended[:, 1:21].ge(6).all(1)).float().mean())
        np.savez_compressed(out / f"{prefix}{partition}-{condition}.npz", predictions=predictions.numpy().astype(np.int16),
                            correct=correct, executed_values=program.values.numpy())
        if condition == "identity":
            identity_correct = correct
        for i, identifier in enumerate(records.record_ids):
            meta = metadata[identifier.rsplit("::q", 1)[0]]
            rows.append({"record_id": identifier, "condition": condition, "correct": int(correct[i]),
                         "operation": "+".join(meta["witness"]), "depth": meta["minimum_depth"]})
    csv_rows(out / f"{prefix}{partition}-trials.csv", rows)
    write_json(out / f"{prefix}{partition}-summary.json", summaries)
    # Evidence appears once per episode, despite having three query records.
    unique_indices, seen = [], set()
    for i, identifier in enumerate(records.record_ids):
        episode = identifier.rsplit("::q", 1)[0]
        if episode not in seen:
            unique_indices.append(i)
            seen.add(episode)
    evidence = values[unique_indices]
    entropy = -(evidence * evidence.clamp_min(1e-38).log2()).sum(-1)
    grouped = defaultdict(list)
    for j, i in enumerate(unique_indices):
        label = "+".join(metadata[records.record_ids[i].rsplit("::q", 1)[0]]["witness"])
        grouped[label].append(j)
    diagnostics = {"episodes": len(unique_indices), "argmax_codes": torch.unique(evidence.argmax(-1), dim=0).tolist(),
                   "mean_max_probability": float(evidence.max(-1).values.mean()),
                   "mean_slot_entropy_bits": entropy.mean(0).tolist(),
                   "largest_probability_range_across_evidence": float((evidence.max(0).values-evidence.min(0).values).max()),
                   "argmax_is_only_a_projection": True}
    if partition == "val_id":
        atlas = []
        for operation, indices in sorted(grouped.items()):
            v = evidence[indices]
            valid = [i for i, identifier in enumerate(records.record_ids)
                     if "+".join(metadata[identifier.rsplit("::q", 1)[0]]["witness"]) == operation]
            atlas.append({"operation": operation, "episodes": len(indices),
                          "mean_max_probability": float(v.max(-1).values.mean()),
                          "mean_entropy_bits": float(entropy[indices].mean()),
                          "argmax_codes": torch.unique(v.argmax(-1), dim=0).tolist(),
                          "correct": int(identity_correct[valid].sum()), "queries": len(valid)})
        diagnostics["atlas"] = atlas
    write_json(out / f"{prefix}{partition}-channel-diagnostics.json", diagnostics)
    return summaries, diagnostics


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = SymbolicConfig(**checkpoint["model_config"])
    assert config.channel == "relaxed"
    producer, consumer = make_producer("nli", config).to(device), make_consumer(config).to(device)
    producer.load_state_dict(checkpoint["producer"])
    consumer.load_state_dict(checkpoint["consumer"])
    producer.eval()
    consumer.eval()
    assert module_hash(producer) == checkpoint["producer_hash"]
    assert module_hash(consumer) == checkpoint["consumer_hash"]
    return checkpoint, producer, consumer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    out = new_run(args.output)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    path = args.training / "checkpoint.pt"
    digest = sha(path)
    ckpt, producer, consumer = load_model(path, args.device)
    assert ckpt["data_manifest_sha256"] == sha(args.data / "manifest.json")
    for name, expected in ckpt["source_hashes"].items():
        assert sha(ROOT / name) == expected, name
    for name, expected in read_manifest(args.data)["checksums"].items():
        verify_file(args.data / name, expected)
    seed = ckpt["config"]["analysis_seed"]
    results, diagnostics = {}, {}
    results["val_id"], diagnostics["val_id"] = score(producer, consumer, args.data, "val_id", out, seed, args.device)
    write_json(out / "frozen-development-interpretation.json", diagnostics["val_id"])
    for partition in ("test_id", "test_ood"):
        results[partition], diagnostics[partition] = score(producer, consumer, args.data, partition, out, seed, args.device)
    assert module_hash(producer) == ckpt["producer_hash"]
    assert module_hash(consumer) == ckpt["consumer_hash"]
    assert sha(path) == digest
    final, fp, fc = load_model(args.training / "final-checkpoint.pt", args.device)
    final_scores, final_diagnostics = score(fp, fc, args.data, "val_id", out, seed, args.device, prefix="final-")
    assert module_hash(fp) == final["producer_hash"] and module_hash(fc) == final["consumer_hash"]
    summary = {"selected_update": ckpt["update"], "checkpoint_sha256": digest, "seed": ckpt["seed"],
               "scores": results, "channel_diagnostics": diagnostics,
               "final_update_development_only": {"update": final["update"], "scores": final_scores,
                                                  "channel_diagnostics": final_diagnostics},
               "limits": "Single-seed exploratory soft-code/workspace extension. Argmax is not the native representation. No finite discrete capacity, acquisition or paper-reproduction claim."}
    write_json(out / "summary.json", summary)
    write_json(out / "verification.json", {"checkpoint_unchanged": True, "models_unchanged": True,
        "all_data_checksums_verified": True, "all_source_hashes_match": True,
        "script_sha256": sha(__file__), "helper_sha256": sha(ROOT / "scripts/analyse_nli_abstractions.py"),
        "outcome_files": {p.name: sha(p) for p in sorted(out.glob("*.npz"))}})
    print(json.dumps({"scores": results, "development_channel": diagnostics["val_id"]}, indent=2))


if __name__ == "__main__":
    main()
