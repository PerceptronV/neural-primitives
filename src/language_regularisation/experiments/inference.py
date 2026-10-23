"""Support-only program inference on resident or independently acquired consumers."""

import hashlib
from pathlib import Path

import torch

from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.data.deepcoder.published import published_folds
from language_regularisation.data.manifests import read_episodes
from language_regularisation.evaluation.symbolic import evaluate_episodes
from language_regularisation.models.symbolic import SymbolicConfig, make_consumer

from .io import new_run, read_manifest, verify_file
from .symbolic import load_checkpoint


def evaluate_checkpoint(
    checkpoint,
    data_directory,
    output,
    partition="val_id",
    *,
    consumer_checkpoint=None,
    support_count=1,
    search_steps=0,
    device="cpu",
):
    root = Path(data_directory)
    manifest = read_manifest(root)
    ckpt, model, producer = load_checkpoint(checkpoint, device)
    digest = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    if digest != ckpt["data_manifest_sha256"]:
        raise ValueError("Dataset differs from producer checkpoint")
    out = new_run(output)
    if consumer_checkpoint:
        replacement = torch.load(consumer_checkpoint, map_location=device, weights_only=False)
        if (
            replacement["producer_hash"] != ckpt["producer_hash"]
            or replacement["data_manifest_sha256"] != digest
        ):
            raise ValueError("Consumer was acquired from another producer or dataset")
        consumer = make_consumer(SymbolicConfig(**replacement["model_config"])).to(device)
        consumer.load_state_dict(replacement["consumer"])
        if (
            replacement.get("consumer_hash") is not None
            and module_hash(consumer) != replacement["consumer_hash"]
        ):
            raise ValueError("Acquired consumer hash mismatch")
    elif ckpt["consumer"] is not None:
        consumer = (
            producer.reference
            if ckpt.get("reference_resident")
            else make_consumer(model).to(device)
        )
        consumer.load_state_dict(ckpt["consumer"])
        if ckpt.get("consumer_hash") is not None and module_hash(consumer) != ckpt["consumer_hash"]:
            raise ValueError("Resident consumer hash mismatch")
    else:
        raise ValueError(
            "Pure acquisition producers require an independently acquired consumer checkpoint"
        )
    if partition == "test_published":
        path = root / "published_original.jsonl"
        verify_file(path, manifest["checksums"][path.name])
        episodes = [
            episode
            for episode, _ in published_folds(
                path, manifest["experiment"], support_count=support_count
            )
        ]
    else:
        path = root / f"{partition}.jsonl"
        verify_file(path, manifest["checksums"][path.name])
        episodes = list(read_episodes(path))
    result = evaluate_episodes(
        producer,
        consumer,
        episodes,
        support_count=support_count,
        search_steps=search_steps,
        device=device,
    )
    result.update(
        partition=partition,
        diagnostic=ckpt["diagnostic"],
        consumer_kind="replacement" if consumer_checkpoint else "resident",
        data_manifest_sha256=digest,
    )
    write_json(out / "evaluation.json", result)
    return {
        "output": str(out),
        "partition": partition,
        "summary": result["summary"],
        "diagnostic": result["diagnostic"],
    }
