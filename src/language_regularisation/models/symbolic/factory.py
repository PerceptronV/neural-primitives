"""Consumer construction never copies reference weights or embeddings."""

from .guards import assert_independent
from .neo.producer import NEOProducer
from .nli.producer import NLIProducer
from .shared.consumers import CategoricalConsumer, WholeCodeConsumer, WorkspaceConsumer


def make_producer(architecture, config):
    if architecture != "neo" and config.neo_quantizer != "categorical":
        raise ValueError("The optional VQ control is NEO-only")
    factories = {"nli": NLIProducer, "neo": NEOProducer}
    if architecture not in factories:
        raise ValueError(f"Unknown architecture {architecture!r}")
    return factories[architecture](config)


def make_consumer(config):
    return {
        "workspace": WorkspaceConsumer,
        "categorical": CategoricalConsumer,
        "whole": WholeCodeConsumer,
    }[config.consumer_mode](config)


def build_symbolic_pair(architecture, config):
    producer, consumer = make_producer(architecture, config), make_consumer(config)
    assert_independent(producer, consumer)
    return producer, consumer


def make_direct_predictor(config):
    from .shared.direct import DirectConditionalPredictor

    return DirectConditionalPredictor(config)
