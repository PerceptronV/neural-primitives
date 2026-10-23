"""Label-free exemplar VQ autoencoder and a permanently frozen symbol exporter.

The random-initialised CNN is trained solely to reconstruct its own RGB input.
The reconstruction decoder and continuous code vectors never cross to a policy.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from language_regularisation.common.interfaces import Producer, Program

from .vision import VisualCNN


@dataclass(frozen=True)
class VQConfig:
    alphabet: int = 4
    slots: int = 3
    latent_dim: int = 32
    commitment_weight: float = 0.25

    def __post_init__(self):
        if min(self.alphabet, self.slots, self.latent_dim) < 1 or self.commitment_weight < 0:
            raise ValueError("Invalid VQ dimensions or commitment weight")


class VQExemplarProducer(Producer):
    """Learned Euclidean codebook; no EMA state or label-dependent objectives."""

    def __init__(self, config=None):
        super().__init__()
        config = config or VQConfig()
        self.config = config
        self.alphabet = config.alphabet
        self.slots = config.slots
        self.channel = "discrete"
        self.encoder = VisualCNN()
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.head = nn.Sequential(
            nn.Linear(4096, 256), nn.GELU(), nn.Linear(256, config.slots * config.latent_dim)
        )
        self.codebook = nn.Parameter(torch.empty(config.alphabet, config.latent_dim))
        nn.init.uniform_(self.codebook, -1 / config.alphabet, 1 / config.alphabet)
        self.decoder = nn.Sequential(
            nn.Linear(config.slots * config.latent_dim, 128 * 8 * 8),
            nn.GELU(),
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def _encode(self, exemplar):
        if not exemplar.is_floating_point() or not torch.isfinite(exemplar).all():
            raise ValueError("Exemplar must be finite float RGB normalised by uint8 / 255")
        if exemplar.numel() == 0 or exemplar.min() < 0 or exemplar.max() > 1:
            raise ValueError("Exemplar RGB must be in [0,1]")
        latent = self.head(self.pool(self.encoder(exemplar)).flatten(1)).reshape(
            -1, self.config.slots, self.config.latent_dim
        )
        distances = (latent[:, :, None] - self.codebook[None, None]).square().sum(-1)
        ids = distances.argmin(-1)
        quantised = F.embedding(ids, self.codebook)
        return latent, quantised, ids

    def forward(self, exemplar):
        _, _, ids = self._encode(exemplar)
        values = F.one_hot(ids, self.config.alphabet).to(exemplar)
        return Program(
            values, torch.ones(ids.shape, dtype=torch.bool, device=ids.device), "discrete"
        )

    def pretraining_loss(self, exemplar):
        latent, quantised, _ = self._encode(exemplar)
        # Identity STE sends reconstruction gradients to the encoder. Codebook
        # values learn exclusively through the explicitly declared codebook MSE.
        straight = latent + (quantised - latent).detach()
        reconstructed = self.decoder(straight.flatten(1))
        reconstruction = F.mse_loss(reconstructed, exemplar)
        commitment = F.mse_loss(latent, quantised.detach())
        codebook = F.mse_loss(quantised, latent.detach())
        loss = reconstruction + codebook + self.config.commitment_weight * commitment
        return loss, {
            "reconstruction": reconstruction,
            "commitment": commitment,
            "codebook": codebook,
        }


class FrozenProducer(Producer):
    """Own a producer, lock every parameter and mode, and strip all diagnostics."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.train(False)

    @property
    def config(self):
        return self.base.config

    @property
    def channel(self):
        return self.base.channel

    def train(self, mode=True):
        super().train(False)
        return self

    def requires_grad_(self, requires_grad=True):
        if requires_grad:
            raise ValueError("A frozen representation cannot be unfrozen in policy training")
        return super().requires_grad_(False)

    def forward(self, *evidence):
        with torch.no_grad():
            return self.base(*evidence).detached()


def frozen_from_checkpoint(
    checkpoint,
    *,
    device="cpu",
    expected_scene_manifest_sha256=None,
    expected_training_manifest_sha256=None,
    expected_training_families=None,
    expected_split_seed=None,
):
    """Validate a self-contained representation payload, then lock all parameters."""
    from language_regularisation.common.provenance import module_hash

    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("kind") != "unsupervised-vq-exemplar"
        or checkpoint.get("status") != "complete"
        or checkpoint.get("pretraining_partition") != "train_fit"
        or checkpoint.get("data", {}).get("labels_used") is not False
    ):
        raise ValueError("Not a completed, fit-only unsupervised representation checkpoint")
    provenance = checkpoint.get("provenance", {})
    if (
        expected_scene_manifest_sha256 is not None
        and provenance.get("scene_manifest_sha256") != expected_scene_manifest_sha256
    ):
        raise ValueError("Representation and policy scene declaration differ")
    if (
        expected_training_manifest_sha256 is not None
        and provenance.get("training_manifest_sha256") != expected_training_manifest_sha256
    ):
        raise ValueError("Representation and policy training collection differ")
    if expected_split_seed is not None and provenance.get("split_seed") != expected_split_seed:
        raise ValueError("Representation and policy fit allocation seed differ")
    if expected_training_families is not None and set(
        checkpoint["data"]["candidate_families"]
    ) != set(expected_training_families):
        raise ValueError("Representation and policy train_fit families differ")
    if checkpoint["normalisation"].get("rgb") != "uint8 / 255; no fitted image statistics":
        raise ValueError("Representation image normalisation mismatch")
    model = VQExemplarProducer(VQConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["producer"])
    if module_hash(model) != checkpoint["producer_hash"]:
        raise ValueError("Representation producer hash mismatch")
    return FrozenProducer(model.to(device))
