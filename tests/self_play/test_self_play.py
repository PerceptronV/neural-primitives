"""Scientific boundaries: execution semantics, exact reward and detached PG."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.discrete_lm.model import LanguageModel
from experiments.self_play.__main__ import run
from experiments.self_play.executor import Brainfuck, Execution
from experiments.self_play.objectives import (
    adam_direction,
    alignment_rewards,
    byte_losses,
    generator_objective,
    program_log_probs,
)
from experiments.self_play.pool import Pool, Sample
from experiments.self_play.train import Config, SelfPlay, make_models

MODEL = {
    "width": 8,
    "heads": 2,
    "depth": 1,
    "continuous_ff_width": 16,
    "context": 8,
    "rope_base": 10000.0,
}
CONFIG = Config(
    rounds=3, fresh=2, replay=1, mutation=1, max_program_length=6, microbatch=2, warmup=2
)


def execute(code, *, steps=1000, tape=32, length=8):
    return Brainfuck(steps, tape).execute(tuple(map(ord, code)), np.random.default_rng(13), length)


@pytest.mark.parametrize(
    "program, expected",
    [
        ("+++[>+.<-]F", [1, 2, 3, 0]),
        ("-.F++++.", [255, 0, 0, 0]),
        ("[+.", [1, 0, 0, 0]),  # unmatched '[' is a no-op, not a loop to end-of-file
        ("+].", [1, 0, 0, 0]),
        ("++Z.", [0, 0, 0, 0]),
        ("++R.>.", [0, 2, 0, 0]),
        ("++L>.", [6, 0, 0, 0]),
        ("++N<.", [254, 0, 0, 0]),
        ("++C.>.>.", [0, 2, 2, 0]),
        ("++W.>.", [0, 1, 0, 0]),
        ("+>++>+++<<V", [1, 2, 3, 0]),
        ("+G+.", [1, 0, 0, 0]),
        ("+H+.", [1, 0, 0, 0]),
        ("X.", [16, 0, 0, 0]),
    ],
)
def test_machine_semantics(program, expected):
    assert execute(program, length=4).output.tolist() == expected


def test_execution_bounds_macro_cost_rng_and_wrap():
    result = execute("+[+]")
    assert result.steps <= 1000 and result.emitted == 0
    assert execute("+[.]", length=4).output.tolist() == [1] * 4
    limited = execute("+[>+<]", steps=13)
    assert limited.steps == 13 and limited.emitted == 0
    assert execute("X.", steps=17).emitted == 0
    assert execute("X.", steps=18).output[0] == 16
    assert execute("<+>.<.", tape=2).output[:2].tolist() == [0, 1]
    a, b = execute(",.,.,."), execute(",.,.,.")
    assert np.array_equal(a.output, b.output) and a.emitted == 3
    assert execute("++[>++[>+<-]<-]", steps=1000).niche[0] == 2
    with pytest.raises(ValueError):
        execute("python")


def test_shared_architecture_independent_initialisation_and_byte_only_loss():
    generator, learner = make_models(MODEL, Brainfuck(), 9, "cpu")
    assert isinstance(generator, LanguageModel) and isinstance(learner, LanguageModel)
    assert generator.variant == learner.variant == "continuous"
    assert generator.embedding.weight.data_ptr() != learner.embedding.weight.data_ptr()
    assert not torch.equal(generator.embedding.weight, learner.embedding.weight)
    assert generator.spec == learner.spec
    output = torch.tensor([[17, 0, 0, 0]])
    expected = F.cross_entropy(learner(torch.tensor([[ord("O"), 17, 0, 0]]))[0], output[0])
    torch.testing.assert_close(byte_losses(learner, output)[0], expected)


def test_jvp_reward_matches_explicit_row_gradients_and_adam_preconditioning():
    _, learner = make_models(MODEL, Brainfuck(), 5, "cpu")
    learner.double()
    optimiser = torch.optim.AdamW(
        learner.parameters(), lr=0.002, betas=(0.8, 0.95), eps=1e-6, weight_decay=0
    )
    past = {n: p.detach().clone() for n, p in learner.named_parameters()}
    output = torch.tensor([[1, 2, 3, 0], [10, 11, 0, 0]])
    byte_losses(learner, output).mean().backward()
    optimiser.step()
    optimiser.zero_grad(set_to_none=True)
    direction = adam_direction(learner, optimiser, past)
    name, parameter = next(iter(learner.named_parameters()))
    variance = optimiser.state[parameter]["exp_avg_sq"] / (1 - 0.95)
    torch.testing.assert_close(
        direction[name], (past[name] - parameter.detach()) * 0.002 / (variance.sqrt() + 1e-6)
    )
    actual = alignment_rewards(learner, output, direction)
    expected = []
    with sdpa_kernel(SDPBackend.MATH):
        for row in output:
            gradients = torch.autograd.grad(
                byte_losses(learner, row[None]).sum(), tuple(learner.parameters())
            )
            expected.append(
                sum(
                    (g * direction[n]).sum()
                    for (n, _), g in zip(learner.named_parameters(), gradients)
                ).abs()
            )
    torch.testing.assert_close(actual, torch.stack(expected), rtol=1e-8, atol=1e-9)
    assert not actual.requires_grad and actual.min() > 0
    assert all(p.grad is None for p in learner.parameters())


def test_model_construction_preserves_callers_rng():
    before = torch.get_rng_state().clone()
    make_models(MODEL, Brainfuck(), 42, "cpu")
    assert torch.equal(torch.get_rng_state(), before)


def test_policy_mask_and_eos_scores_match_sampling(tmp_path):
    trainer = SelfPlay(MODEL, CONFIG, Brainfuck(), tmp_path / "history")
    samples = trainer._sample(16)
    scores = program_log_probs(trainer.generator, [s.tokens for s in samples], trainer.executor)
    torch.testing.assert_close(
        scores.detach(), torch.tensor([s.proposal_log_prob for s in samples])
    )
    for sample in samples:
        assert 1 <= len(sample.tokens) <= CONFIG.max_program_length
        assert set(sample.tokens) <= set(trainer.executor.alphabet)
        assert ord("F") not in sample.tokens[:-1]
    # Changing forbidden output logits cannot change the restricted policy.
    with torch.no_grad():
        forbidden = list(set(range(256)) - set(trainer.executor.alphabet))
        trainer.generator.head.weight[forbidden] += 100
    changed = program_log_probs(trainer.generator, [s.tokens for s in samples], trainer.executor)
    torch.testing.assert_close(scores.detach(), changed.detach())


def test_generator_gradient_excludes_mutations_and_detaches_reward_and_ratio():
    logp = torch.tensor([-2.0, -3.0, -4.0], requires_grad=True)
    rewards = torch.tensor([1.0, 2.0, 4.0], requires_grad=True)
    proposals = torch.tensor([-2.0, float("nan"), -5.0])
    loss, _ = generator_objective(logp, rewards, torch.ones(3), proposals, 19, 0, 0)
    loss.backward()
    assert logp.grad[1] == 0 and rewards.grad is None
    advantage = (rewards.detach() - rewards.detach().mean()) / (
        rewards.detach().std(correction=0) + 1e-8
    )
    assert logp.grad[0] == pytest.approx(float(-advantage[0] / 2))
    assert logp.grad[2] == pytest.approx(float(-math.e * advantage[2] / 2))
    # Mutation-only batches still imitate; all-zero rewards remain finite.
    logp2 = torch.tensor([-2.0, -3.0], requires_grad=True)
    loss2, _ = generator_objective(
        logp2, torch.tensor([1.0, 3.0]), torch.ones(2), torch.full((2,), float("nan")), 19, 0, 1
    )
    loss2.backward()
    torch.testing.assert_close(logp2.grad, torch.tensor([-0.25, -0.75]))
    zero, _ = generator_objective(
        logp2, torch.zeros(2), torch.ones(2), torch.full((2,), float("nan")), 19, 0.01, 1
    )
    assert zero == 0


def test_importance_clip_and_uniform_prior_penalty():
    logp = torch.tensor([-1.0, -2.0], requires_grad=True)
    loss, _ = generator_objective(
        logp, torch.zeros(2), torch.tensor([1, 2]), torch.tensor([-101.0, 98.0]), 19, 0.1, 0
    )
    loss.backward()
    expected = (
        torch.tensor([math.exp(20), math.exp(-20)])
        * 0.1
        * (logp.detach() + torch.tensor([1, 2]) * math.log(19))
        / 2
    )
    torch.testing.assert_close(logp.grad, expected)


def test_replay_preserves_proposal_density_and_mutation_origin():
    pool, executor = Pool(), Brainfuck()
    fresh = Sample(tuple(map(ord, "+.F")), -9.0)
    mutation = Sample(tuple(map(ord, "++.F")), None, "mutation")
    executions = [execute("+.F"), execute("++.F")]
    pool.update([fresh, mutation], executions, [2.0, 3.0])
    replay = pool.previous(np.random.default_rng(4), 2, 0, executor, 8)
    assert {s.proposal_log_prob for s in replay} == {-9.0, None}
    assert all(s.origin == "replay" for s in replay)
    mutations = pool.previous(np.random.default_rng(4), 0, 20, executor, 3)
    assert all(s.origin == "mutation" and s.proposal_log_prob is None for s in mutations)
    assert all(1 <= len(s.tokens) <= 3 for s in mutations)
    pool.update(replay, executions, [0.0, 0.0])
    assert len(pool.replay) == 2
    assert max(score for entries in pool.elites.values() for _, score in entries) == 3 * 0.97


class OtherLanguage:
    vocab_size, alphabet, start_token, end_token = 16, (2, 5, 9), 1, 9

    def execute(self, program, rng, output_length):
        assert set(program) <= set(self.alphabet)
        return Execution(np.full(output_length, 7, dtype=np.uint8), (0,), output_length, 1)


def test_executor_swap_round_updates_exact_halfway_history_and_warmup(tmp_path):
    trainer = SelfPlay(MODEL, replace(CONFIG, rounds=4), OtherLanguage(), tmp_path / "history")
    initial = trainer.learner.embedding.weight.detach().clone()
    metrics = [trainer.step()[0] for _ in range(3)]
    assert metrics[0]["reward_mean"] == 0
    assert metrics[1]["reward_mean"] > 0 and metrics[2]["reward_mean"] > 0
    assert [m["learner_lr"] for m in metrics] == [CONFIG.lr / 2, CONFIG.lr, CONFIG.lr]
    assert not torch.equal(initial, trainer.learner.embedding.weight)
    assert len(list((tmp_path / "history").glob("*.pt"))) == 4
    assert all(m["output_bytes"] == 4 * 7 for m in metrics)
    # At e=2 the exact reference is theta_1, not theta_0 or theta_2.
    reference = torch.load(tmp_path / "history/00000001.pt", weights_only=True)
    reference_next = torch.load(tmp_path / "history/00000002.pt", weights_only=True)
    assert not torch.equal(reference["embedding.weight"], reference_next["embedding.weight"])
    # At e=3, halfway is still theta_1; a one-step window would incorrectly use theta_2.
    output = torch.full((1, 7), 7, dtype=torch.long)
    expected = alignment_rewards(
        trainer.learner, output, adam_direction(trainer.learner, trainer.learner_opt, reference)
    )[0]
    wrong_window = alignment_rewards(
        trainer.learner,
        output,
        adam_direction(trainer.learner, trainer.learner_opt, reference_next),
    )[0]
    assert not torch.isclose(expected, wrong_window)
    assert trainer.step()[0]["reward_mean"] == pytest.approx(float(expected), rel=2e-5)
    with pytest.raises(ValueError, match="budget"):
        trainer.step()


def test_microbatch_weighting_and_uniform_control_share_initial_learner(tmp_path):
    a = SelfPlay(MODEL, replace(CONFIG, microbatch=1), OtherLanguage(), tmp_path / "a")
    b = SelfPlay(MODEL, replace(CONFIG, microbatch=4), OtherLanguage(), tmp_path / "b")
    control = SelfPlay(MODEL, replace(CONFIG, uniform=True), OtherLanguage(), tmp_path / "c")
    for p, q in zip(a.learner.parameters(), control.learner.parameters()):
        assert torch.equal(p, q)
    initial_generator = {n: p.detach().clone() for n, p in control.generator.named_parameters()}
    for _ in range(3):
        a.step()
        b.step()
        control.step()
    for p, q in zip(a.learner.parameters(), b.learner.parameters()):
        torch.testing.assert_close(p, q, rtol=2e-5, atol=2e-6)
    for n, p in control.generator.named_parameters():
        assert torch.equal(p, initial_generator[n])
    assert control.pool.replay == [] and not list((tmp_path / "c").glob("*.pt"))


def test_cli_saves_all_rounds_and_rejects_overwrite(tmp_path):
    cfg = {
        "model": MODEL,
        "training": {
            "rounds": 2,
            "fresh": 2,
            "mutation": 0,
            "replay": 0,
            "max_program_length": 4,
            "microbatch": 1,
        },
        "executor": {"max_steps": 32, "tape_length": 8},
    }
    output = tmp_path / "run"
    run(cfg, output)
    assert json.loads((output / "status.json").read_text())["status"] == "complete"
    records = [json.loads(row) for row in (output / "programs.jsonl").read_text().splitlines()]
    assert len(records) == 2 and all(len(r["programs"]) == 2 for r in records)
    checkpoint = torch.load(output / "checkpoint.pt", weights_only=False)
    assert checkpoint["round"] == 2 and checkpoint["learner_optimiser"]["state"]
    assert (output / "source/experiments/discrete_lm/model.py").is_file()
    with pytest.raises(FileExistsError):
        run(cfg, output)
    cfg["model"] = dict(MODEL, context=1)
    with pytest.raises(ValueError):
        run(cfg, tmp_path / "failed")
    assert (
        json.loads((tmp_path / "failed/status.json").read_text())["status"]
        == "failed_or_interrupted"
    )
