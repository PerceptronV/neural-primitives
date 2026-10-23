"""Positive assertions with deliberate-break tests for interface isolation."""

import torch


def state_snapshot(module):
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def assert_unchanged(module, snapshot):
    current = module.state_dict()
    if current.keys() != snapshot.keys() or any(
        not torch.equal(current[k], v) for k, v in snapshot.items()
    ):
        raise ValueError("Frozen producer mutated during acquisition or inference")


def assert_independent(producer, consumer):
    def pointers(module):
        return {
            p.untyped_storage().data_ptr()
            for p in list(module.parameters()) + list(module.buffers())
            if p.numel()
        }

    if pointers(producer) & pointers(consumer):
        raise ValueError("Consumer contains shared producer parameter or buffer storage")
