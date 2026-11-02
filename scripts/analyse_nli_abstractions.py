"""Freeze development code interpretation, then retain every ID/OOD outcome."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.data.sequence.semantics import NormalForm, library
from language_regularisation.data.serialization import TypedSerializer
from language_regularisation.experiments.io import load_records, new_run, read_manifest, verify_file
from language_regularisation.models.symbolic import SymbolicConfig, make_consumer, make_producer
from language_regularisation.training.core import stop_at_eos, symbolic_exact_matches

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_rows(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hard_program(ids, alphabet):
    values = F.one_hot(ids, alphabet).float()
    return Program(values, torch.ones(ids.shape, dtype=torch.bool, device=ids.device), "discrete")


def transform_codes(ids, condition, *, seed):
    result = ids.clone()
    if condition == "no_code":
        result.zero_()
    elif condition == "shuffled":
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))
        result = result[order.to(ids.device)]
    elif condition == "reverse":
        result = result.flip(1)
    elif condition.startswith("drop_"):
        result[:, int(condition.split("_")[1])] = 0
    elif condition != "identity":
        raise ValueError(condition)
    return result


def episode_summary(ids, correct, seed):
    groups = defaultdict(list)
    for identifier, ok in zip(ids, correct):
        groups[identifier.rsplit("::q", 1)[0]].append(bool(ok))
    means = np.array([np.mean(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    draws = means[rng.integers(len(means), size=(2000, len(means)))].mean(1)
    return {"correct": int(np.sum(correct)), "count": len(correct),
            "exact_accuracy": float(np.mean(correct)),
            "all_query_accuracy": float(np.mean([all(v) for v in groups.values()])),
            "episode_bootstrap_95": np.quantile(draws, [.025, .975]).tolist(),
            "uncertainty_scope": "Resampled support episodes conditional on this model and split; no generator-seed uncertainty."}


@torch.no_grad()
def score_partition(producer, consumer, data, partition, out, conditions, device, seed):
    records = load_records(data, partition, 3)
    code_pieces = []
    for start in range(0, len(records), 128):
        batch = records.batch(slice(start, start + 128), device)
        code_pieces.append(producer.export(batch["support_x"], batch["support_y"]).ids.cpu())
    codes = torch.cat(code_pieces)
    metadata = {r["id"]: r for r in map(json.loads, (data / f"{partition}.metadata.jsonl").read_text().splitlines())}
    np.savez_compressed(out / f"{partition}-evidence.npz", codes=codes.numpy(),
                        **{key: value.numpy().astype(np.int16) for key, value in records.tensors.items()})
    write_json(out / f"{partition}-identities.json", list(records.record_ids))
    rows, summary, identity_predictions = [], {}, None
    for condition in conditions:
        interventions = transform_codes(codes, condition, seed=seed)
        predictions = []
        for start in range(0, len(records), 128):
            x = records.tensors["query_x"][start:start + 128].to(device)
            program = hard_program(interventions[start:start + 128].to(device), producer.config.alphabet_size)
            predictions.append(consumer(x, program).argmax(-1).cpu())
        predictions = torch.cat(predictions)
        correct = symbolic_exact_matches(predictions, records.tensors["query_y"]).numpy()
        summary[condition] = episode_summary(records.record_ids, correct, seed)
        np.savez_compressed(out / f"{partition}-{condition}.npz", predictions=predictions.numpy().astype(np.int16),
                            correct=correct, executed_codes=interventions.numpy())
        if condition == "identity":
            identity_predictions = predictions
        for i, identifier in enumerate(records.record_ids):
            meta = metadata[identifier.rsplit("::q", 1)[0]]["attributes"]
            rows.append({"record_id": identifier, "condition": condition, "correct": int(correct[i]),
                         "depth": meta["minimum_depth"], "operation": "+".join(meta["witness"]),
                         "code": " ".join(map(str, interventions[i].tolist()))})
    csv_rows(out / f"{partition}-trials.csv", rows)
    write_json(out / f"{partition}-summary.json", summary)
    return records, codes, rows, summary, identity_predictions


def development_atlas(rows, codes, records):
    index = {identifier: i for i, identifier in enumerate(records.record_ids)}
    by_operation = defaultdict(list)
    for row in rows:
        if row["condition"] == "identity":
            by_operation[row["operation"]].append(row)
    atlas = []
    for operation, group in sorted(by_operation.items()):
        episodes = {}
        for row in group:
            episode = row["record_id"].rsplit("::q", 1)[0]
            code = tuple(codes[index[row["record_id"]]].tolist())
            if episode in episodes and episodes[episode] != code:
                raise AssertionError("Same evidence induced different deterministic codes")
            episodes[episode] = code
        counter = Counter(episodes.values())
        modal, frequency = counter.most_common(1)[0]
        atlas.append({"operation": operation, "code": " ".join(map(str, modal)),
                      "episodes": len(episodes), "modal_episodes": frequency,
                      "modal_fraction": frequency / len(episodes), "distinct_codes": len(counter),
                      "correct": sum(r["correct"] for r in group), "queries": len(group),
                      "exact_accuracy": sum(r["correct"] for r in group) / len(group),
                      **{f"slot_{i}": value for i, value in enumerate(modal)}})
    return atlas


@torch.no_grad()
def semantic_probes(consumer, atlas, observed_symbols, out, device, seed):
    """Labels diagnose frozen execution; they never supervise a neural parameter."""
    codec = TypedSerializer()
    rng = np.random.default_rng(seed)
    inputs = rng.integers(0, 100, size=(128, 20)).tolist()
    x = torch.tensor([codec.encode_inputs((tuple(v),)) for v in inputs], device=device)
    functions = {"identity": NormalForm(), **library()}
    expected = {name: torch.tensor([codec.encode_output(fn(v)) for v in inputs], device=device)
                for name, fn in functions.items()}
    results, arrays = [], {}
    probes = [("modal_code", row["operation"], [row[f"slot_{i}"] for i in range(4)]) for row in atlas]
    probes += [("single_symbol", str(symbol), [symbol]) for symbol in observed_symbols]
    for kind, label, code in probes:
        ids = torch.tensor(code, device=device).expand(len(x), -1)
        raw = consumer(x, hard_program(ids, consumer.config.alphabet_size)).argmax(-1)
        predictions = stop_at_eos(raw)
        agreements = {name: float(predictions.eq(target).all(1).float().mean())
                      for name, target in expected.items()}
        best = max(agreements, key=agreements.get)
        # Zero ties are explicitly not an identified operation.
        results.append({"kind": kind, "label": label, "code": " ".join(map(str, code)),
                        "best_primitive": best if agreements[best] > 0 else "unidentified",
                        "best_exact_agreement": agreements[best],
                        "intended_exact_agreement": agreements.get(label),
                        "agreements": agreements})
        arrays[f"{kind}-{label}"] = raw.cpu().numpy().astype(np.int16)
    np.savez_compressed(out / "semantic-probe-predictions.npz", inputs=np.array(inputs), **arrays)
    write_json(out / "semantic-probes.json", results)
    # Each ordered pair uses complete modal codes, extending 4 to 8 recurrent steps.
    # This is an explicit execution-budget intervention, not a trained channel claim.
    original = consumer.config
    consumer.config = replace(original, program_length=8)
    pair_results, pair_predictions = [], []
    try:
        for first in atlas:
            for second in atlas:
                code = [row[f"slot_{i}"] for row in (first, second) for i in range(4)]
                ids = torch.tensor(code, device=device).expand(32, -1)
                raw = consumer(x[:32], hard_program(ids, original.alphabet_size)).argmax(-1)
                function = functions[second["operation"]].after(functions[first["operation"]])
                target = torch.tensor([codec.encode_output(function(v)) for v in inputs[:32]], device=device)
                correct = stop_at_eos(raw).eq(target).all(1).cpu().numpy()
                pair_results.append({"first": first["operation"], "second": second["operation"],
                                     "correct": int(correct.sum()), "count": len(correct),
                                     "exact_accuracy": float(correct.mean())})
                pair_predictions.append(raw.cpu().numpy().astype(np.int16))
    finally:
        consumer.config = original
    csv_rows(out / "concatenated-code-compositions.csv", pair_results)
    np.savez_compressed(out / "concatenated-code-compositions.npz", predictions=np.stack(pair_predictions),
                        inputs=np.array(inputs[:32]))
    return results, pair_results


def figures(out, atlas, training):
    plt = use_headless()
    fig, ax = plt.subplots(figsize=(8, 9))
    matrix = np.array([[row[f"slot_{i}"] for i in range(4)] for row in atlas])
    ax.imshow(matrix, cmap="tab20", vmin=0, vmax=63, aspect="auto")
    for i, row in enumerate(matrix):
        for j, symbol in enumerate(row):
            ax.text(j, i, str(symbol), ha="center", va="center", color="black",
                    bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none", "pad": 1})
    ax.set_yticks(range(len(atlas)), [f'{r["operation"]:>3}   exact {r["exact_accuracy"]:.0%}   modal {r["modal_fraction"]:.0%}' for r in atlas])
    ax.set_xticks(range(4), ["Slot 1", "Slot 2", "Slot 3", "Slot 4"])
    ax.grid(False)
    fig.tight_layout()
    save_figure(fig, out / "code-atlas", title="NLI development codes: modal evidence code and exact query accuracy", data=atlas)
    fig.savefig(out / "code-atlas.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    trace = json.loads((training / "validation.json").read_text())
    for ax, key, label in zip(axes, ["exact_accuracy", "loss"], ["ID exact accuracy", "ID cross-entropy"]):
        ax.plot([r["update"] for r in trace], [r[key] for r in trace], marker=".")
        ax.set_xlabel("Training updates")
        ax.set_ylabel(label)
    fig.tight_layout()
    save_figure(fig, out / "learning-curve", title="NLI COMPOSE: seed 0 development learning curve", data=trace, close=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    out = new_run(args.output)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    checkpoint_path = args.training / "checkpoint.pt"
    checkpoint_digest = sha(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    assert ckpt["data_manifest_sha256"] == sha(args.data / "manifest.json")
    for path, digest in ckpt["source_hashes"].items():
        assert sha(ROOT / path) == digest, path
    manifest = read_manifest(args.data)
    for name, digest in manifest["checksums"].items():
        verify_file(args.data / name, digest)
    config = SymbolicConfig(**ckpt["model_config"])
    producer, consumer = make_producer("nli", config).to(args.device), make_consumer(config).to(args.device)
    producer.load_state_dict(ckpt["producer"])
    consumer.load_state_dict(ckpt["consumer"])
    producer.eval()
    consumer.eval()
    hashes = (module_hash(producer), module_hash(consumer))
    assert hashes == (ckpt["producer_hash"], ckpt["consumer_hash"])
    seed = ckpt["config"]["analysis_seed"]
    records, codes, rows, val, _ = score_partition(producer, consumer, args.data, "val_id", out,
        ["identity", "no_code", "shuffled", "reverse"] + [f"drop_{i}" for i in range(4)], args.device, seed)
    atlas = development_atlas(rows, codes, records)
    csv_rows(out / "development-code-atlas.csv", atlas)
    frozen_interpretation = {"atlas": atlas, "observed_symbols": sorted(set(codes.flatten().tolist())),
                            "checkpoint_sha256": checkpoint_digest,
                            "scope": "Development-only interpretation fixed before final ID/OOD inference"}
    write_json(out / "frozen-interpretation.json", frozen_interpretation)
    probes, pairs = semantic_probes(consumer, atlas, frozen_interpretation["observed_symbols"], out, args.device, seed)
    results = {"val_id": val}
    for partition in ("test_id", "test_ood"):
        _, _, _, results[partition], _ = score_partition(producer, consumer, args.data, partition, out,
            ["identity", "no_code", "shuffled"], args.device, seed)
    summary = {"checkpoint_sha256": checkpoint_digest, "selected_update": ckpt["update"],
               "seed": ckpt["seed"], "analysis_seed": seed, "scores": results,
               "development_distinct_codes": len(set(map(tuple, codes.tolist()))),
               "development_observed_symbols": frozen_interpretation["observed_symbols"],
               "atlas": atlas, "semantic_probes": probes,
               "concatenated_code_composition": {"correct": sum(r["correct"] for r in pairs),
                   "count": sum(r["count"] for r in pairs), "recurrent_steps": 8,
                   "scope": "529 ordered primitive pairs, 32 common independent probe inputs; extended execution budget, no parameter updates"},
               "limitations": ["Single development generator seed; no fresh-consumer acquisition test",
                   "Fixed length20/modulo100 domain; no general variable-length or arbitrary-integer claim",
                   "Hard-code/workspace/task-only NLI extension, not published-paper reproduction",
                   "Finite semantic probes do not prove functional equivalence",
                   "Single-symbol workspace states need not decode meaningfully outside trained four-step contexts"]}
    write_json(out / "summary.json", summary)
    figures(out, atlas, args.training)
    assert (module_hash(producer), module_hash(consumer)) == hashes
    assert sha(checkpoint_path) == checkpoint_digest
    write_json(out / "verification.json", {"checkpoint_unchanged": True, "model_hashes_unchanged": True,
        "source_hashes_match": True, "all_data_checksums_verified": True,
        "analysis_script_sha256": sha(__file__),
        "frozen_interpretation_sha256": sha(out / "frozen-interpretation.json"),
        "outcome_files": {path.name: sha(path) for path in sorted(out.glob("*.npz"))}})
    print(json.dumps({"selected_update": ckpt["update"], "scores": results,
                      "distinct_codes": summary["development_distinct_codes"]}, indent=2))


if __name__ == "__main__":
    main()
