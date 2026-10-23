"""Source-like VQ is an explicit original-objective adaptation, not the default."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from language_regularisation.common.provenance import frozen_values, module_hash
from language_regularisation.models.symbolic import SymbolicConfig, make_consumer, make_producer
from language_regularisation.models.symbolic.neo.quantizer import NormalisedVQControl
from language_regularisation.models.symbolic.neo.selection import per_example_nll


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
        neo_quantizer="normalized_vq",
        **kwargs,
    )


def test_quantised_vectors_use_normalised_identity_ste_and_parameter_codebook():
    torch.manual_seed(4)
    quantizer = NormalisedVQControl(config())
    latent = torch.randn(3, 8, requires_grad=True)
    before = module_hash(quantizer)
    symbols, vector, terms = quantizer.quantise(latent, training=False)
    assert symbols.shape == (3, 4)
    torch.testing.assert_close(vector, quantizer(symbols))
    gradient = torch.autograd.grad(vector.sum(), latent, retain_graph=True)[0]
    expected = torch.autograd.grad(F.normalize(latent, dim=-1).sum(), latent)[0]
    torch.testing.assert_close(gradient, expected)
    (terms["commitment"].mean() + terms["codebook"].mean()).backward()
    assert quantizer.embedding.grad.isfinite().all() and quantizer.embedding.grad.abs().sum() > 0
    assert module_hash(quantizer) == before


def test_vq_control_exports_replayable_hard_symbols_and_finite_objective():
    torch.manual_seed(13)
    model = make_producer("neo", config()).eval()
    x = torch.tensor([[[1, 2, 3, 0]], [[3, 4, 5, 0]]])
    y = x.flip(-1)
    before = module_hash(model)
    program = model(x, y).validate()
    assert {"commitment", "codebook", "quantizer"} <= program.diagnostics.keys()
    replay = model.reference(x[:, 0], program.detached())
    torch.testing.assert_close(
        per_example_nll(replay, y[:, 0], 0), program.diagnostics["support_reconstruction"]
    )
    loss = model.auxiliary_loss(program, objective="ungrouped_reconstruction")
    loss.backward()
    for parameter in (model.head.weight, model.reference.control.embedding):
        assert (
            parameter.grad is not None
            and parameter.grad.isfinite().all()
            and parameter.grad.abs().sum() > 0
        )
    assert module_hash(model) == before
    fresh = make_consumer(config())
    assert not set(map(id, model.parameters())) & set(map(id, fresh.parameters()))
    fresh(x[:, 0], program.detached()).square().mean().backward()
    with frozen_values(model, detach=True):
        model(x, y)
    assert module_hash(model) == before
    with pytest.raises(ValueError, match="original-objective"):
        model.auxiliary_loss(program, objective="task_only")


def test_vq_is_explicit_discrete_neo_control():
    assert SymbolicConfig(observation_vocab=11).neo_quantizer == "categorical"
    with pytest.raises(ValueError):
        config(channel="continuous")
    with pytest.raises(ValueError):
        make_producer("nli", config())
    # Whole-code replacement consumers remain independent of the reference VQ.
    make_consumer(replace(config(), consumer_mode="whole"))
