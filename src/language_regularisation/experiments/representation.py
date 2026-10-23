"""Fit-only unsupervised exemplar representation, with a frozen checkpoint API."""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from language_regularisation.common.provenance import environment, module_hash, write_json
from language_regularisation.models.manipulation.vq import (
    VQConfig,
    VQExemplarProducer,
    frozen_from_checkpoint,
)
from language_regularisation.training.core import BatchSchedule

from .io import new_run
from .manipulation_data import load_corpora, verify_collection


@dataclass(frozen=True)
class RepresentationTraining:
    updates: int = 1000
    batch_size: int = 32
    learning_rate: float = 2e-4
    gradient_clip: float = 2.0
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self):
        if (
            min(self.updates, self.batch_size) < 1
            or self.learning_rate <= 0
            or self.gradient_clip < 0
        ):
            raise ValueError("Invalid representation training settings")


class ExemplarRecords:
    """Read RGB only, once per family and pixel hash, without loading action arrays."""

    def __init__(self, records):
        if records.partition != "train_fit":
            raise ValueError("VQ pretraining requires train_fit only")
        self.paths = []
        self.hashes = []
        self.record_ids = []
        families = set()
        pixels = set()
        files = []
        # Respect any frame subset and preserve deterministic input order.
        for episode_index, _ in records.index:
            metadata = records.metadata[episode_index]
            family = metadata["family_id"]
            if metadata["split"] != "train":
                raise ValueError("Representation contains evaluation scenes")
            if family not in records.normalisation.training_families:
                raise ValueError(
                    "Representation family absent from train_fit normalisation provenance"
                )
            if family in families:
                continue
            families.add(family)
            path = records.paths[episode_index]
            with np.load(path, allow_pickle=False) as data:
                image = data["exemplar"]
            self._validate_rgb(image)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest in pixels:
                continue
            pixels.add(digest)
            self.paths.append(path)
            self.hashes.append(digest)
            self.record_ids.append(f"{family}::exemplar:{digest}")
            files.append(
                {
                    "family_id": family,
                    "file": path.name,
                    "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "exemplar_sha256": digest,
                }
            )
        if not self.paths:
            raise ValueError("Empty exemplar fit allocation")
        self.normalisation = records.normalisation
        self.provenance = {
            "partition": "train_fit",
            "labels_used": False,
            "distinct_exemplars": len(self.paths),
            "candidate_families": sorted(families),
            "examples": files,
            "deduplication": "first episode per family, then exact RGB SHA-256",
            "record_ids_sha256": hashlib.sha256("\n".join(self.record_ids).encode()).hexdigest(),
        }

    @staticmethod
    def _validate_rgb(image):
        if image.shape != (128, 128, 3) or image.dtype != np.uint8:
            raise ValueError("Representation expects uint8 RGB128 exemplars")

    def __len__(self):
        return len(self.paths)

    def batch(self, indices, device="cpu"):
        images = []
        for raw_index in indices:
            index = int(raw_index)
            with np.load(self.paths[index], allow_pickle=False) as data:
                image = data["exemplar"]
            self._validate_rgb(image)
            if hashlib.sha256(image.tobytes()).hexdigest() != self.hashes[index]:
                raise ValueError("Exemplar changed after fit allocation")
            images.append(torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255)
        return torch.stack(images).to(device)


def pretrain_records(records, output, config=None, training=None, *, provenance=None):
    """Fixed-budget RGB reconstruction; no validation or task reward selection."""
    config = config or VQConfig()
    training = training or RepresentationTraining()
    out = new_run(output)
    start = time.perf_counter()
    try:
        examples = ExemplarRecords(records)
        torch.manual_seed(training.seed)
        model = VQExemplarProducer(config).to(training.device)
        initial_hash = module_hash(model)
        optimiser = torch.optim.Adam(model.parameters(), lr=training.learning_rate)
        schedule = BatchSchedule(len(examples), training.batch_size, training.seed)
        trace = []
        seen = set()
        with FlopCounterMode(display=False) as counter:
            for update in range(training.updates):
                indices = schedule.next()
                seen.update(int(i) for i in indices)
                exemplar = examples.batch(indices, training.device)
                optimiser.zero_grad(set_to_none=True)
                loss, terms = model.pretraining_loss(exemplar)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite VQ loss")
                loss.backward()
                if training.gradient_clip:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), training.gradient_clip, error_if_nonfinite=True
                    )
                optimiser.step()
                trace.append(
                    {
                        "update": update + 1,
                        "loss": float(loss.detach()),
                        **{k: float(v.detach()) for k, v in terms.items()},
                    }
                )
        model.eval()
        checkpoint = {
            "format_version": 1,
            "kind": "unsupervised-vq-exemplar",
            "status": "complete",
            "model_config": asdict(config),
            "training_config": asdict(training),
            "producer": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "initial_producer_hash": initial_hash,
            "producer_hash": module_hash(model),
            "pretraining_partition": "train_fit",
            "data": examples.provenance,
            "normalisation": {
                "rgb": "uint8 / 255; no fitted image statistics",
                "policy": examples.normalisation.to_dict(),
            },
            "objective": "RGB reconstruction + codebook MSE + commitment_weight * commitment MSE",
            "selection": "final fixed-budget update; no validation or task labels",
            "freeze_policy": "all producer parameters, codebook and decoder frozen during policy training",
            "provenance": dict(provenance or {}),
            "environment": {**environment(), "torch": str(torch.__version__)},
            "costs": {
                "updates": training.updates,
                "exemplar_presentations": training.updates * training.batch_size,
                "distinct_exemplars_seen": len(seen),
                "flops": int(counter.get_total_flops()),
                "flops_basis": "supported PyTorch operations, reconstruction forward and backward",
                "elapsed_seconds": time.perf_counter() - start,
            },
        }
        torch.save(checkpoint, out / "checkpoint.pt")
        write_json(out / "training.json", {"trace": trace, "costs": checkpoint["costs"]})
        metadata = {k: v for k, v in checkpoint.items() if k != "producer"}
        write_json(out / "complete.json", metadata)
        return {
            "status": "complete",
            "output": str(out),
            "producer_hash": checkpoint["producer_hash"],
            "costs": checkpoint["costs"],
        }
    except Exception as exc:
        write_json(
            out / "failed.json",
            {
                "status": "failed",
                "error": repr(exc),
                "elapsed_seconds": time.perf_counter() - start,
            },
        )
        raise


def train(config, training_directory, validation_directory, output):
    """Use the same checksum-verified family allocation as the policy runner."""
    fit, _, _, _ = load_corpora(
        training_directory,
        validation_directory,
        horizon=1,
        split_seed=config.get("split_seed", 4101),
    )
    manifest = verify_collection(training_directory, "train")
    provenance = {
        "scene_manifest_sha256": manifest["scene_manifest_sha256"],
        "training_manifest_sha256": hashlib.sha256(
            (Path(training_directory) / "manifest.json").read_bytes()
        ).hexdigest(),
        "split_seed": config.get("split_seed", 4101),
    }
    return pretrain_records(
        fit,
        output,
        VQConfig(**config.get("model", {})),
        RepresentationTraining(**config.get("training", {})),
        provenance=provenance,
    )


def load_frozen(path, *, device="cpu", **expected_provenance):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return frozen_from_checkpoint(checkpoint, device=device, **expected_provenance)
