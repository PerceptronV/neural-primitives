"""Closed-loop evaluation of a frozen policy against predeclared scene manifests."""

import hashlib
import json
from pathlib import Path

import torch

from language_regularisation.common.provenance import module_hash
from language_regularisation.data.manipulation.episodes import Normalisation
from language_regularisation.data.manipulation.manifests import load_manifest
from language_regularisation.data.manipulation.scenes import SceneSpec
from language_regularisation.environments.manipulation import (
    PhysicsConfig,
    YAMEnvironment,
    render_exemplar,
)
from language_regularisation.models.manipulation.factory import build_manipulation_pair

from .provenance import freeze_sources
from .rollouts import evaluate_policy, execution_settings


def evaluate_checkpoint(
    checkpoint,
    manifest,
    split,
    output,
    device="cpu",
    consumer_checkpoint=None,
    execution_steps=None,
    temporal_decay=None,
    shard_index=0,
    shard_count=1,
):
    declaration = load_manifest(manifest)
    if split not in declaration["splits"]:
        raise ValueError("Unknown declared split")
    if not 0 <= shard_index < shard_count:
        raise ValueError("Invalid evaluation shard")
    rows = declaration["splits"][split][shard_index::shard_count]
    if not rows:
        raise ValueError("Empty evaluation shard")
    torch.set_float32_matmul_precision("highest")
    checkpoint = Path(checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    if saved.get("kind") != "manipulation":
        raise ValueError("Not a manipulation checkpoint")
    if saved.get("scene_manifest_sha256") != declaration["sha256"]:
        raise ValueError("Checkpoint scene manifest hash differs from evaluation declaration")
    normalisation = Normalisation.from_dict(saved["normalisation"])
    config = {**saved["config"], "regime": "evaluation"}
    if config.get("condition") in {"frozen_vq", "vq"} and saved.get("representation") is None:
        raise ValueError("Frozen VQ evaluation requires the embedded representation checkpoint")
    pair = build_manipulation_pair(
        config,
        representation_checkpoint=saved.get("representation"),
        device=device,
        expected_scene_manifest_sha256=declaration["sha256"],
        expected_training_manifest_sha256=saved.get("training_manifest_sha256"),
        expected_training_families=normalisation.training_families,
        expected_split_seed=config.get("split_seed", 4101),
    )
    if (
        saved.get("condition", pair.condition) != pair.condition
        or saved.get("effective_model", pair.model_config) != pair.model_config
    ):
        raise ValueError(
            "Saved manipulation condition or effective model differs from its configuration"
        )
    producer, consumer = pair.producer, pair.consumer
    execution_steps, temporal_decay = execution_settings(consumer, execution_steps, temporal_decay)
    producer.load_state_dict(saved["producer"])
    if saved.get("producer_hash") != module_hash(producer):
        raise ValueError("Producer hash mismatch")
    state = saved.get("consumer")
    consumer_hash = saved.get("consumer_hash")
    if consumer_checkpoint is not None:
        replacement = torch.load(consumer_checkpoint, map_location=device, weights_only=False)
        required = {"consumer", "producer_hash", "normalisation", "scene_manifest_sha256"}
        if replacement.get("kind") != "manipulation_consumer" or not required <= replacement.keys():
            raise ValueError(
                "Acquired consumer must include structured interface and scene provenance"
            )
        if replacement["producer_hash"] != saved["producer_hash"]:
            raise ValueError("Consumer was acquired under a different producer hash")
        if replacement["scene_manifest_sha256"] != declaration["sha256"]:
            raise ValueError(
                "Acquired consumer scene manifest hash differs from evaluation declaration"
            )
        if replacement["normalisation"] != saved["normalisation"]:
            raise ValueError("Acquired consumer normalisation differs from the trained interface")
        for key in ("training_collection_sha256", "validation_collection_sha256"):
            if key in saved and replacement.get(key) != saved[key]:
                raise ValueError("Acquired consumer collection binding differs")
        state = replacement["consumer"]
        consumer_hash = replacement.get("consumer_hash")
    if state is None:
        raise ValueError(
            "Generator-only acquisition checkpoint requires a separately acquired consumer checkpoint"
        )
    consumer.load_state_dict(state)
    if consumer_hash is not None and consumer_hash != module_hash(consumer):
        raise ValueError("Consumer hash mismatch")
    if split != "train":
        families = {row["scene"]["family_id"] for row in declaration["splits"][split]}
        if families & set(normalisation.training_families):
            raise ValueError("Evaluation scenes overlap normalisation training")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source = freeze_sources(output)
    freeze = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "manifest_sha256": declaration["sha256"],
        "producer_hash": module_hash(producer),
        "consumer_hash": module_hash(consumer),
        "consumer_checkpoint_sha256": hashlib.sha256(
            Path(consumer_checkpoint).read_bytes()
        ).hexdigest()
        if consumer_checkpoint
        else None,
        "source_manifest_sha256": source,
        "split": split,
        "device": device,
        "execution_steps": execution_steps,
        "temporal_decay": temporal_decay,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "record_ids": [row["record_id"] for row in rows],
    }
    (output / "freeze.json").write_text(json.dumps(freeze, indent=2) + "\n")
    config = PhysicsConfig(**declaration["physics"])
    records = []
    for row in rows:
        scene = SceneSpec.from_dict(row["scene"])
        exemplar = render_exemplar(scene.target, row["exemplar_seed"], config.diameters)
        with YAMEnvironment(scene, config) as world:
            result = evaluate_policy(
                world,
                producer,
                consumer,
                normalisation,
                exemplar,
                execution_steps,
                device,
                temporal_decay=temporal_decay,
                oracle_factors=scene.target.tuple
                if pair.condition == "privileged_oracle"
                else None,
            )
        result.update(record_id=row["record_id"], exemplar_seed=row["exemplar_seed"])
        records.append(result)
        with (output / "trials.jsonl").open("a") as file:
            file.write(json.dumps(result) + "\n")
    summary = {
        "trials": len(records),
        "successes": sum(r["success"] for r in records),
        "wrong_object_pickups": sum(r["wrong_object_pickup"] for r in records),
        "grasp_failures_after_correct_selection": sum(
            r["grasp_failure_after_correct_selection"] for r in records
        ),
        **freeze,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
