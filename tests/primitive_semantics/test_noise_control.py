"""The counterfactual scales generator sampling only."""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import primitive_semantics_noise as control
from experiments.nli_paper_control import model
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.common.interfaces import Program


def test_scale_one_and_half_preserve_rng_and_noiseless_probabilities():
    config = SymbolicConfig(observation_vocab=101, alphabet_size=16, channel='relaxed', sample_relaxed=True, temperature=.5)
    logits = torch.randn(3, 4, 16)
    previous = model.channel_values
    try:
        torch.manual_seed(97)
        expected, diagnostic = control.ORIGINAL(logits, config, training=True)
        rng = torch.get_rng_state()
        control.install(1)
        torch.manual_seed(97)
        actual, same = model.channel_values(logits, config, training=True)
        assert torch.equal(actual, expected)
        assert torch.equal(torch.get_rng_state(), rng)
        control.install(.5)
        torch.manual_seed(97)
        reduced, reduced_diagnostic = model.channel_values(logits, config, training=True)
        assert torch.equal(torch.get_rng_state(), rng)
        assert torch.equal(diagnostic['probabilities'], reduced_diagnostic['probabilities'])
        assert not torch.equal(reduced, expected)
        torch.manual_seed(97)
        explicit = F.gumbel_softmax(logits / .5, tau=config.temperature / .5, hard=False, dim=-1)
        assert torch.equal(reduced, explicit)
        assert torch.equal(model.channel_values(logits, config, training=False)[0], diagnostic['probabilities'])
    finally:
        model.channel_values = previous


def test_generator_patch_does_not_change_noisy_interpreter():
    torch.set_num_threads(1)
    config = SymbolicConfig(observation_vocab=101, max_observation_length=20, width=16,
                            heads=2, feedforward=32, executor_layers=1, encoder_layers=1,
                            alphabet_size=16, program_length=4, channel='relaxed', consumer_mode='categorical',
                            categorical_state='soft', sample_relaxed=True, temperature=8.)
    annealing = {'strategy':'exponential', 'steps':100000,
                 'producer':{'start':8.,'end':.5}, 'interpreter':{'start':2.,'end':.5}}
    _, consumer = model.make_pair(config, annealing)
    consumer.train()
    x = torch.arange(1, 21).repeat(2, 1)
    values = F.one_hot(torch.tensor([[1,2,3,4],[4,3,2,1]]), 16).float()
    programme = Program(values, torch.ones((2,4), dtype=torch.bool), 'relaxed')
    previous = model.channel_values
    try:
        control.install(1)
        torch.manual_seed(13)
        baseline = consumer(x, programme)
        rng = torch.get_rng_state()
        control.install(.5)
        torch.manual_seed(13)
        modified = consumer(x, programme)
        assert torch.equal(modified, baseline)
        assert torch.equal(torch.get_rng_state(), rng)
    finally:
        model.channel_values = previous
