"""Small eager-FP32 self-play loop; one optimiser step per complete round."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from experiments.discrete_lm.model import LanguageModel

from .executor import Executor
from .objectives import (
    adam_direction,
    alignment_rewards,
    byte_losses,
    generator_objective,
    program_log_probs,
)
from .pool import Pool, Sample


@dataclass(frozen=True)
class Config:
    """Unspecified paper hyperparameters are explicit, untuned local choices."""

    seed: int = 0
    rounds: int = 100
    fresh: int = 16
    mutation: int = 4
    replay: int = 4
    max_program_length: int = 64
    microbatch: int = 4
    lr: float = 3e-4
    generator_lr_ratio: float = 1.0
    warmup: int = 10
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip: float | None = None
    kl: float = 0.01
    imitation: float = 1.0
    uniform: bool = False

    def __post_init__(self):
        for name in ("rounds", "fresh", "max_program_length", "microbatch"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("seed", "mutation", "replay", "warmup"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("lr", "generator_lr_ratio", "eps"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("weight_decay", "kl", "imitation"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("Adam betas must be in [0, 1)")
        if self.grad_clip is not None and (
            not math.isfinite(self.grad_clip) or self.grad_clip <= 0
        ):
            raise ValueError("Gradient clipping must be None or finite and positive")


def atomic_save(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def make_models(spec, executor, seed, device):
    """Reuse the continuous LM verbatim, with independent initialisations."""
    if spec["context"] < 2 or spec["depth"] < 1:
        raise ValueError("Expected context >= 2 and at least one Transformer block")
    # Initialisation happens on CPU, so this does not perturb any CUDA RNG.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        learner = LanguageModel(dict(spec, vocab_size=256), "continuous")
        torch.default_generator.manual_seed(seed + 1)
        generator = LanguageModel(dict(spec, vocab_size=executor.vocab_size), "continuous")
    return generator.to(device), learner.to(device)


class SelfPlay:
    """Call step() from an experiment, or use the small CLI in __main__.

    The exact growing lookback uses learner snapshots on disk, without shortened
    windows. This reference implementation trades speed/disk for
    simplicity: no KV cache, compiled executor, mixed precision or distribution.
    """

    def __init__(self, model, config: Config, executor: Executor, history_dir, device="cpu"):
        self.config, self.executor, self.spec = config, executor, dict(model)
        self.device = torch.device(device)
        if config.max_program_length > model["context"]:
            raise ValueError("Program length exceeds model context")
        alphabet = executor.alphabet
        if (
            len(set(alphabet)) != len(alphabet)
            or len(alphabet) < 2
            or executor.end_token not in alphabet
            or executor.start_token in alphabet
            or any(not 0 <= t < executor.vocab_size for t in (*alphabet, executor.start_token))
        ):
            raise ValueError("Invalid executor alphabet/prefix/EOS")
        self.generator, self.learner = make_models(model, executor, config.seed, self.device)
        kwargs = {
            "betas": (config.beta1, config.beta2),
            "eps": config.eps,
            "weight_decay": config.weight_decay,
            "foreach": False,
        }
        self.learner_opt = torch.optim.AdamW(self.learner.parameters(), lr=config.lr, **kwargs)
        self.generator_opt = torch.optim.AdamW(
            self.generator.parameters(), lr=config.lr * config.generator_lr_ratio, **kwargs
        )
        self.sampling_rng = torch.Generator(device=self.device).manual_seed(config.seed + 2)
        self.pool_rng = np.random.default_rng(config.seed + 3)
        self.pool, self.round = Pool(), 0
        self.history_dir = Path(history_dir)
        self.history_dir.mkdir(parents=True, exist_ok=False)
        if not config.uniform:
            self._snapshot()

    def _snapshot(self):
        atomic_save(
            self.history_dir / f"{self.round:08d}.pt",
            {k: v.detach().cpu() for k, v in self.learner.named_parameters()},
        )

    @torch.no_grad()
    def _sample(self, count):
        executor, cfg = self.executor, self.config
        allowed = torch.tensor(executor.alphabet, device=self.device)
        prefix = torch.full((count, 1), executor.start_token, device=self.device, dtype=torch.long)
        finished = torch.zeros(count, device=self.device, dtype=torch.bool)
        probabilities = torch.zeros(count, device=self.device)
        programs = [[] for _ in range(count)]
        for _ in range(cfg.max_program_length):
            if cfg.uniform:
                logits = torch.zeros(count, len(allowed), device=self.device)
            else:
                logits = self.generator(prefix)[:, -1].index_select(-1, allowed)
            log_probs = logits.log_softmax(-1)
            index = torch.multinomial(log_probs.exp(), 1, generator=self.sampling_rng)
            tokens = allowed[index[:, 0]]
            probabilities += log_probs.gather(1, index)[:, 0] * ~finished
            for i, (token, done) in enumerate(zip(tokens.tolist(), finished.tolist())):
                if not done:
                    programs[i].append(token)
            finished |= tokens == executor.end_token
            if finished.all():
                break
            prefix = torch.cat((prefix, tokens[:, None]), 1)
        return [Sample(tuple(p), float(lp)) for p, lp in zip(programs, probabilities.tolist())]

    def _update(self, model, optimiser):
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), self.config.grad_clip or float("inf"), error_if_nonfinite=True
        )
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        return float(norm)

    def step(self):
        cfg, e = self.config, self.round
        if e >= cfg.rounds:
            raise ValueError("Declared round budget is exhausted")
        warm = min((e + 1) / max(cfg.warmup, 1), 1.0)
        self.learner_opt.param_groups[0]["lr"] = cfg.lr * warm
        self.generator_opt.param_groups[0]["lr"] = cfg.lr * cfg.generator_lr_ratio * warm
        samples = (
            []
            if cfg.uniform
            else self.pool.previous(
                self.pool_rng, cfg.replay, cfg.mutation, self.executor, cfg.max_program_length
            )
        )
        count = cfg.fresh + cfg.mutation + cfg.replay
        samples.extend(self._sample(count - len(samples)))
        executions = [
            self.executor.execute(
                sample.tokens,
                np.random.default_rng(np.random.SeedSequence([cfg.seed, e, i, 4])),
                self.spec["context"] - 1,
            )
            for i, sample in enumerate(samples)
        ]
        for result in executions:
            if (
                result.output.dtype != np.uint8
                or result.output.shape != (self.spec["context"] - 1,)
                or not 0 <= result.emitted <= len(result.output)
                or result.steps < 0
            ):
                raise ValueError("Executor must return bounded uint8 byte rows and valid counts")
        outputs = torch.from_numpy(np.stack([r.output for r in executions])).long().to(self.device)
        rewards = torch.zeros(count, device=self.device)
        if not cfg.uniform:
            past = torch.load(
                self.history_dir / f"{e // 2:08d}.pt", map_location=self.device, weights_only=True
            )
            direction = adam_direction(self.learner, self.learner_opt, past)
            if e > 0:
                for start in range(0, count, cfg.microbatch):
                    sl = slice(start, start + cfg.microbatch)
                    rewards[sl] = alignment_rewards(self.learner, outputs[sl], direction)
            del past, direction
        if not torch.isfinite(rewards).all():
            raise FloatingPointError("Non-finite generator rewards")

        self.learner_opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for start in range(0, count, cfg.microbatch):
            loss = byte_losses(self.learner, outputs[start : start + cfg.microbatch]).sum() / count
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite learner loss")
            loss.backward()
            total_loss += float(loss.detach())
        learner_norm = self._update(self.learner, self.learner_opt)
        generator_loss, generator_norm = 0.0, 0.0
        terms = {}
        if not cfg.uniform:
            self.generator_opt.zero_grad(set_to_none=True)
            log_probs = program_log_probs(
                self.generator, [s.tokens for s in samples], self.executor
            )
            lengths = torch.tensor([len(s.tokens) for s in samples], device=self.device)
            proposals = torch.tensor(
                [
                    float("nan") if s.proposal_log_prob is None else s.proposal_log_prob
                    for s in samples
                ],
                device=self.device,
            )
            objective, terms = generator_objective(
                log_probs,
                rewards,
                lengths,
                proposals,
                len(self.executor.alphabet),
                cfg.kl,
                cfg.imitation,
            )
            if not torch.isfinite(objective):
                raise FloatingPointError("Non-finite generator objective")
            objective.backward()
            generator_norm = self._update(self.generator, self.generator_opt)
            generator_loss = float(objective.detach())
            self.pool.update(samples, executions, rewards.tolist())
        self.round += 1
        if not cfg.uniform:
            self._snapshot()
        metrics = dict(
            round=e,
            learner_loss=total_loss,
            learner_bpb=total_loss / math.log(2),
            generator_loss=generator_loss,
            reward_mean=float(rewards.mean()),
            learner_grad_norm=learner_norm,
            generator_grad_norm=generator_norm,
            learner_lr=cfg.lr * warm,
            generator_lr=cfg.lr * cfg.generator_lr_ratio * warm,
            output_bytes=count * outputs.shape[1],
            emitted_bytes=sum(r.emitted for r in executions),
            execution_steps=sum(r.steps for r in executions),
            **{k: float(v) for k, v in terms.items()},
        )
        records = [
            {
                "tokens": list(s.tokens),
                "origin": s.origin,
                "proposal_log_prob": s.proposal_log_prob,
                "reward": float(r),
                "emitted": x.emitted,
                "steps": x.steps,
                "niche": x.niche,
            }
            for s, x, r in zip(samples, executions, rewards.tolist())
        ]
        return metrics, records

    def save(self, path):
        """Final experiment state; the minimal CLI deliberately has no resume mode."""
        atomic_save(
            path,
            {
                "round": self.round,
                "config": asdict(self.config),
                "model": self.spec,
                "generator": self.generator.state_dict(),
                "learner": self.learner.state_dict(),
                "generator_optimiser": self.generator_opt.state_dict(),
                "learner_optimiser": self.learner_opt.state_dict(),
                "sampling_rng": self.sampling_rng.get_state(),
                "pool_rng": self.pool_rng.bit_generator.state,
                "replay": [asdict(s) for s in self.pool.replay],
                "elites": {k: [(asdict(s), r) for s, r in v] for k, v in self.pool.elites.items()},
            },
        )
