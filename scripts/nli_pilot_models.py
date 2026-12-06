"""Small NLI architecture adapters for the released Comp-I pilot."""

import sys
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from experiments.nli_paper_control.model import NormalisedNLIProducer
from language_regularisation.common.interfaces import Program
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.models.symbolic.shared.consumers import CategoricalConsumer


class PilotModel(nn.Module):
    """Accept raw digits in both arms and expose the native search coordinates."""

    def __init__(self, arm: str, upstream: Path):
        super().__init__()
        self.arm = arm
        if arm == "lab":
            upstream = Path(upstream).resolve()
            sys.path.insert(0, str(upstream))
            try:
                from src.models import nli
            finally:
                sys.path.pop(0)
            if Path(nli.__file__).resolve() != upstream / "src/models/nli.py":
                raise RuntimeError(f"Unexpected upstream NLI module: {nli.__file__}")
            self.model = nli.NLI(
                seq_len=10, alphabet_size=10, program_len=4, vocab_size=32,
                d_model=64, n_heads=4, d_ff=128, n_encoder_layers=1,
                n_decoder_layers=1, pos_enc="sine",
            )
        elif arm == "local":
            config = SymbolicConfig(
                observation_vocab=11, pad_id=0, max_observation_length=10,
                alphabet_size=32, program_length=4, width=64, heads=4,
                feedforward=128, encoder_layers=1, executor_layers=1,
                consumer_mode="categorical", categorical_state="soft",
                channel="relaxed", sample_relaxed=True,
            )
            self.producer = NormalisedNLIProducer(config)
            self.consumer = CategoricalConsumer(config)
        else:
            raise ValueError(f"Unknown pilot arm: {arm}")

    def encode(self, x, y):
        if self.arm == "lab":
            return self.model.encode_emb(x, y)
        return self.producer.support_embeddings(x + 1, y + 1)

    def logits(self, e):
        if self.arm == "lab":
            with torch.autocast(device_type=e.device.type, enabled=False):
                return self.model.token_proj(e.float())
        return self.producer.score_norm(self.producer.head(e))

    def interpret(self, x, program, tau):
        """Log probabilities for digits 0–9, preserving the local padding mass."""
        if self.arm == "lab":
            probabilities = self.model.interpret(x, program, tau)
            return probabilities.clamp_min(1e-20).log()
        consumer = self.consumer
        old_config, was_training = consumer.config, consumer.training
        consumer.config = replace(old_config, temperature=1.0 if tau is None else tau)
        try:
            if was_training != (tau is not None):
                consumer.train(tau is not None)
            mask = torch.ones(program.shape[:2], device=program.device, dtype=torch.bool)
            return consumer(x + 1, Program(program, mask, "relaxed"))[..., 1:]
        finally:
            consumer.config = old_config
            if consumer.training != was_training:
                consumer.train(was_training)
