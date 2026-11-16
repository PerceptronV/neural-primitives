import copy

import pytest
import torch
from torch import nn

from experiments.nli_paper_control.hardening import CONDITIONS, evaluate_all, execute, project
from experiments.nli_paper_control.model import make_pair
from experiments.nli_paper_control.run import evaluate
from language_regularisation.common.interfaces import Program
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.models.symbolic.shared.consumers import CategoricalConsumer


def config():
    return SymbolicConfig(
        observation_vocab=7,
        max_observation_length=4,
        width=8,
        heads=2,
        feedforward=16,
        encoder_layers=1,
        executor_layers=1,
        alphabet_size=3,
        program_length=3,
        consumer_mode="categorical",
        categorical_state="soft",
        channel="relaxed",
        sample_relaxed=True,
    )


def annealing():
    return {
        "strategy": "exponential",
        "steps": 20,
        "producer": {"start": 0.5, "end": 0.1},
        "interpreter": {"start": 0.5, "end": 0.5},
    }


def test_hard_state_projects_complete_skip_mixture_not_candidate():
    cfg = SymbolicConfig(
        observation_vocab=3,
        max_observation_length=1,
        width=4,
        heads=1,
        feedforward=4,
        encoder_layers=1,
        executor_layers=1,
        alphabet_size=2,
        program_length=2,
        consumer_mode="categorical",
        channel="relaxed",
        temperature=1.0,
    )
    c = CategoricalConsumer(cfg).eval()
    c.positions = nn.Identity()
    c.transition = nn.ModuleList([])
    with torch.no_grad():
        c.readout.weight.zero_()
        c.readout.bias.copy_(torch.tensor([0.01, 0.39, 0.60]).log())
    x = torch.tensor([[1]])
    v = torch.tensor([[[0.4, 0.6], [0.4, 0.6]]])
    p = Program(v, torch.tensor([[True, False]]), "relaxed")
    with torch.no_grad():
        logits, states = execute(c, x, p, hard_states=True, trace=True)
    # Candidate argmax is2, but 0.4*input + 0.6*candidate has argmax1.
    assert logits.argmax(-1).item() == 1
    assert len(states) == 3
    for state in states:
        assert torch.equal(state, project(state))
    assert torch.equal(states[-1], states[-2])
    with torch.no_grad():
        hardened_program = Program(project(v), p.mask, "relaxed")
        assert execute(c, x, hardened_program, hard_states=True).argmax(-1).item() == 2


@pytest.mark.parametrize("hard_states", [False, True])
def test_validation_rejects_training_mode(hard_states):
    _p, c = make_pair(config(), annealing())
    x = torch.randint(1, 7, (2, 4))
    program = Program(torch.full((2, 3, 3), 1 / 3), torch.ones(2, 3, dtype=torch.bool), "relaxed")
    with pytest.raises(ValueError, match="eval-mode"):
        execute(c, x, program, hard_states=hard_states)


def test_soft_trace_exactly_matches_original_and_hard_trace_is_one_hot_every_step():
    torch.manual_seed(17)
    p, c = make_pair(config(), annealing())
    p.eval()
    c.eval()
    x = torch.randint(1, 7, (2, 4))
    sx = torch.randint(1, 7, (2, 3, 4))
    sy = torch.randint(1, 7, (2, 3, 4))
    with torch.no_grad():
        program = p(sx, sy)
        expected = c(x, program)
        actual, states = execute(c, x, program, trace=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not torch.equal(states[1], project(states[1]))
        _, hard_states = execute(c, x, program, hard_states=True, trace=True)
        for state in hard_states:
            assert torch.equal(state, project(state))
            assert torch.equal(state.sum(-1), torch.ones_like(state[..., 0]))


def test_four_conditions_match_existing_soft_and_program_hard_evaluation_without_mutation(tmp_path):
    torch.manual_seed(19)
    p, c = make_pair(config(), annealing())
    arrays = {
        "x": torch.randint(0, 6, (5, 6, 4), dtype=torch.uint8),
        "y": torch.randint(0, 6, (5, 6, 4), dtype=torch.uint8),
    }
    before = copy.deepcopy((p.state_dict(), c.state_dict(), p.config, c.config))
    rng = torch.get_rng_state().clone()
    result = evaluate_all(p, c, arrays, 2, "cpu", output=tmp_path / "predictions")
    assert set(result["conditions"]) == set(CONDITIONS)
    for mode, condition in [
        ("soft_program_soft_state", "identity"),
        ("hard_program_soft_state", "hard_code"),
    ]:
        expected = evaluate(p, c, arrays, 2, "cpu", condition=condition)
        actual = result["conditions"][mode]
        assert actual["correct"] == expected["correct"]
        assert actual["loss"] == pytest.approx(expected["loss"])
    for mode in ["soft_program_hard_state", "hard_program_hard_state"]:
        assert result["conditions"][mode]["loss"] is None
    assert p.config == before[2] and c.config == before[3]
    for original, model in zip(before[:2], (p, c)):
        for name, value in model.state_dict().items():
            assert torch.equal(value, original[name])
    assert torch.equal(rng, torch.get_rng_state())
    assert len(list(tmp_path.glob("*.npz"))) == 4
