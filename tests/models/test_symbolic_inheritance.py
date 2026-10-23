"""E6 inherits only a copied frozen input/output vocabulary interface."""

from dataclasses import replace

import pytest
import torch

from language_regularisation.common.provenance import module_hash
from language_regularisation.models.symbolic import SymbolicConfig, make_producer
from language_regularisation.models.symbolic.inheritance import make_reference_io_consumer_factory
from language_regularisation.training.acquisition import fresh_consumer


def config(**kwargs):
    return SymbolicConfig(
        observation_vocab=11,
        max_observation_length=4,
        width=8,
        heads=2,
        feedforward=16,
        encoder_layers=1,
        executor_layers=1,
        alphabet_size=4,
        program_length=2,
        **kwargs,
    )


def test_reference_io_is_copied_frozen_and_everything_else_is_fresh():
    torch.manual_seed(2)
    producer = make_producer("neo", config()).eval()
    before = module_hash(producer)
    factory = make_reference_io_consumer_factory(producer, config())
    first = fresh_consumer(factory, 7)
    second = fresh_consumer(factory, 11)
    inherited = {"encoder.embedding.weight", "readout.weight", "readout.bias"}
    source = dict(producer.reference.named_parameters())
    left = dict(first.named_parameters())
    right = dict(second.named_parameters())
    for name in inherited:
        assert torch.equal(left[name], source[name]) and torch.equal(right[name], source[name])
        assert left[name].data_ptr() != source[name].data_ptr() != right[name].data_ptr()
        assert left[name].data_ptr() != right[name].data_ptr()
        assert not left[name].requires_grad
    assert all(p.requires_grad for name, p in left.items() if name not in inherited)
    assert not torch.equal(left["control.embedding"], source["control.embedding"])
    assert not torch.equal(left["control.embedding"], right["control.embedding"])
    assert factory.provenance["source_hash"] == before
    assert factory.provenance["frozen_parameters"] == sorted(inherited)
    x = torch.tensor([[[1, 2, 3, 0]]])
    code = producer(x, x.flip(-1)).detached()
    optimizer = torch.optim.Adam(first.parameters(), lr=0.001)
    first(x[:, 0], code).square().mean().backward()
    optimizer.step()
    for name in inherited:
        torch.testing.assert_close(left[name], source[name])
    assert module_hash(producer) == before


def test_inheritance_rejects_incompatible_and_stale_sources():
    producer = make_producer("neo", config())
    with pytest.raises(ValueError, match="workspace"):
        make_reference_io_consumer_factory(producer, replace(config(), consumer_mode="whole"))
    with pytest.raises(ValueError, match="dimensions"):
        make_reference_io_consumer_factory(producer, replace(config(), width=16))
    with pytest.raises(TypeError, match="reference"):
        make_reference_io_consumer_factory(make_producer("nli", config()), config())
    factory = make_reference_io_consumer_factory(producer, config())
    with torch.no_grad():
        producer.reference.readout.bias.add_(1)
    with pytest.raises(ValueError, match="changed"):
        factory()
