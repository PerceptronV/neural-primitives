"""Explicit E6 input/output inheritance, separate from complete replacement."""

from __future__ import annotations

import torch

from language_regularisation.common.provenance import module_hash

from .guards import assert_independent
from .shared.consumers import WorkspaceConsumer


class ReferenceIOConsumerFactory:
    """Freeze a copied vocabulary embedding/readout, initialise all other weights anew.

    Reference Transformer layers, token codebook, transitions and any optimiser
    state are never inherited. The copies own independent storage in each learner.
    """

    inherited_names = ("encoder.embedding.weight", "readout.weight", "readout.bias")

    def __init__(self, producer, consumer_config):
        reference = getattr(producer, "reference", None)
        if not isinstance(reference, WorkspaceConsumer):
            raise TypeError("E6 requires a complete NEO workspace reference")
        if consumer_config.consumer_mode != "workspace":
            raise ValueError("Reference input/output inheritance requires a workspace consumer")
        source = reference.config
        if (consumer_config.width, consumer_config.observation_vocab, consumer_config.pad_id) != (
            source.width,
            source.observation_vocab,
            source.pad_id,
        ):
            raise ValueError("Reference and consumer vocabulary/width/padding dimensions differ")
        if (
            consumer_config.channel,
            consumer_config.channel_width,
            consumer_config.program_length,
        ) != (source.channel, source.channel_width, source.program_length):
            raise ValueError("Reference inheritance cannot change the frozen language dimensions")
        self.producer = producer
        self.config = consumer_config
        self.source_hash = module_hash(producer)
        parameters = dict(reference.named_parameters())
        self.values = {
            name: parameters[name].detach().cpu().clone() for name in self.inherited_names
        }
        self.provenance = {
            "condition": "reference_io_embeddings",
            "source_hash": self.source_hash,
            "frozen_parameters": sorted(self.inherited_names),
            "interpretation": "E6 inherited frozen observation input embedding and affine output readout; all remaining consumer state freshly initialised",
            "complete_replacement": False,
        }

    def __call__(self):
        if module_hash(self.producer) != self.source_hash:
            raise ValueError("Reference producer changed after freezing E6 inheritance")
        consumer = WorkspaceConsumer(self.config)
        parameters = dict(consumer.named_parameters())
        with torch.no_grad():
            for name, value in self.values.items():
                parameters[name].copy_(value)
                parameters[name].requires_grad_(False)
        assert_independent(self.producer, consumer)
        return consumer


def make_reference_io_consumer_factory(producer, consumer_config):
    """Return a seed-compatible factory with an explicit ``provenance`` record."""
    return ReferenceIOConsumerFactory(producer, consumer_config)
