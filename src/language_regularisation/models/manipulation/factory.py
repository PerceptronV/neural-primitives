"""Condition factories with explicit privileged inputs and frozen VQ ownership."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from language_regularisation.common.interfaces import Consumer, Producer
from language_regularisation.training.core import ManipulationAdapter

from .compact import CompactACTConsumer, CompactDirectProducer, CompactExemplarProducer
from .consumer import ACTConsumer
from .producer import DirectExemplarProducer, ExemplarProducer, OracleFactorProducer
from .vq import frozen_from_checkpoint


@dataclass
class ManipulationPair:
    producer: Producer
    consumer: Consumer
    consumer_factory: Callable[[], Consumer]
    adapter: ManipulationAdapter
    condition: str
    model_config: dict
    representation: dict | None = None


def build_manipulation_pair(
    config,
    *,
    representation_checkpoint=None,
    device="cpu",
    expected_scene_manifest_sha256=None,
    expected_training_manifest_sha256=None,
    expected_training_families=None,
    expected_split_seed=None,
):
    """The optional representation payload can be embedded in a policy checkpoint."""
    aliases = {
        "learned": "learned_exemplar",
        "direct": "direct_exemplar",
        "oracle": "privileged_oracle",
        "vq": "frozen_vq",
    }
    condition = config.get("condition", "learned_exemplar")
    condition = aliases.get(condition, condition)
    if condition not in {"learned_exemplar", "direct_exemplar", "privileged_oracle", "frozen_vq"}:
        raise ValueError("Unknown manipulation condition")
    if config.get("regime") == "acquisition" and condition in {"privileged_oracle", "frozen_vq"}:
        raise ValueError(
            "Acquisition producer training requires a learnable producer; frozen/oracle controls use consumer training"
        )
    model = dict(config.get("model", {}))
    architecture = model.get("architecture", "act")
    if architecture not in {"act", "compact_cvae"}:
        raise ValueError("Unknown manipulation architecture")
    compact = architecture == "compact_cvae"
    temperature = model.pop("temperature", 1.0)
    model.setdefault("alphabet", 4)
    model.setdefault("slots", 3)
    model.setdefault("channel", "discrete")
    representation = None
    if condition == "learned_exemplar":
        producer = (CompactExemplarProducer if compact else ExemplarProducer)(
            alphabet=model["alphabet"],
            slots=model["slots"],
            channel=model["channel"],
            temperature=temperature,
        )
    elif condition == "direct_exemplar":
        model.update(alphabet=64 if compact else 256, slots=64, channel="continuous")
        producer = CompactDirectProducer() if compact else DirectExemplarProducer()
    elif condition == "privileged_oracle":
        model.update(alphabet=4, slots=3, channel="discrete")
        producer = OracleFactorProducer()
    else:
        source = (
            representation_checkpoint
            if representation_checkpoint is not None
            else config.get("representation_checkpoint")
        )
        if source is None:
            raise ValueError("Frozen VQ requires an unsupervised representation checkpoint")
        representation = (
            source
            if isinstance(source, dict)
            else torch.load(source, map_location="cpu", weights_only=True)
        )
        producer = frozen_from_checkpoint(
            representation,
            device=device,
            expected_scene_manifest_sha256=expected_scene_manifest_sha256,
            expected_training_manifest_sha256=expected_training_manifest_sha256,
            expected_training_families=expected_training_families,
            expected_split_seed=expected_split_seed,
        )
        if (model["alphabet"], model["slots"], model["channel"]) != (
            producer.config.alphabet,
            producer.config.slots,
            "discrete",
        ):
            raise ValueError("Frozen representation and declared policy channel dimensions differ")
    constructor = CompactACTConsumer if compact else ACTConsumer
    parameters = {key: value for key, value in model.items() if key != "architecture"}

    def factory():
        consumer = constructor(**parameters).to(device)
        consumer.execution = dict(config.get("execution", {}))
        return consumer

    return ManipulationPair(
        producer.to(device),
        factory(),
        factory,
        ManipulationAdapter(
            privileged_oracle=condition == "privileged_oracle",
            cvae=compact and model.get("use_cvae", True),
            kl_weight=config.get("kl_weight", 10.0),
        ),
        condition,
        model,
        representation,
    )
