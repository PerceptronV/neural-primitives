"""Equations 1–5 of arXiv:2609.30063v1, independent of program semantics."""

import math

import torch
from torch.func import functional_call, jvp
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def byte_losses(model, outputs):
    """Mean next-byte CE per row; zero-filled output tails are training data."""
    prefix = torch.full_like(outputs[:, :1], ord("O"))
    inputs = torch.cat((prefix, outputs[:, :-1]), dim=1)
    logits = model(inputs)
    return (
        F.cross_entropy(logits.flatten(0, 1), outputs.flatten(), reduction="none")
        .reshape_as(outputs)
        .mean(1)
    )


def adam_direction(model, optimiser, past):
    """P_e * (theta_floor(e/2) - theta_e), using pre-update AdamW moments."""
    names = {id(p): name for name, p in model.named_parameters()}
    direction = {}
    for group in optimiser.param_groups:
        beta2 = group["betas"][1]
        for parameter in group["params"]:
            name = names[id(parameter)]
            state = optimiser.state.get(parameter, {})
            if not state:  # round zero: past == current, no Adam moments yet
                direction[name] = torch.zeros_like(parameter)
                continue
            step = int(state["step"].item())
            variance = state["exp_avg_sq"] / (1 - beta2**step)
            scale = group["lr"] / (variance.sqrt() + group["eps"])
            direction[name] = (past[name].to(parameter) - parameter.detach()) * scale
    return direction


@torch.no_grad()
def alignment_rewards(model, outputs, direction):
    """One JVP returns every row's directional derivative, without gradient banks.

    The local math-attention scope is required for forward AD on CPU and CUDA.
    This is an exact directional derivative, not a finite-difference reward.
    """
    params = dict(model.named_parameters())

    def losses(weights):
        return byte_losses(lambda x: functional_call(model, weights, (x,)), outputs)

    with sdpa_kernel(SDPBackend.MATH):
        _, derivative = jvp(losses, (params,), (direction,))
    return derivative.abs()


def program_log_probs(model, programs, executor):
    """Sequence log probabilities under the SAME restricted policy as sampling.

    EOS is included when sampled; rows reaching the length cap are censored
    prefixes, with no forced EOS or fictitious probability for one.
    """
    device = next(model.parameters()).device
    lengths = torch.tensor([len(p) for p in programs], device=device)
    targets = torch.full(
        (len(programs), int(lengths.max())), executor.end_token, device=device, dtype=torch.long
    )
    for i, program in enumerate(programs):
        targets[i, : len(program)] = torch.tensor(program, device=device)
    inputs = torch.cat((torch.full_like(targets[:, :1], executor.start_token), targets[:, :-1]), 1)
    allowed = torch.tensor(executor.alphabet, device=device)
    logits = model(inputs).index_select(-1, allowed)
    lookup = torch.full((executor.vocab_size,), -1, device=device, dtype=torch.long)
    lookup[allowed] = torch.arange(len(allowed), device=device)
    selected = logits.log_softmax(-1).gather(-1, lookup[targets].unsqueeze(-1)).squeeze(-1)
    mask = torch.arange(targets.shape[1], device=device)[None] < lengths[:, None]
    return (selected * mask).sum(1)


def generator_objective(log_probs, rewards, lengths, proposal_log_probs, alphabet_size, kl, ei):
    """Mutation proposals are NaN and excluded from PG, but included in SFT.

    Replay keeps its original sampling probability. All reward, advantage and
    importance-ratio factors are detached, as in the paper's surrogate loss.
    """
    rewards = rewards.detach()
    prior = -lengths * math.log(alphabet_size)
    advantage = (rewards - rewards.mean()) / (rewards.std(correction=0) + 1e-8)
    advantage = (advantage - kl * (log_probs.detach() - prior)).detach()
    eligible = torch.isfinite(proposal_log_probs)
    if eligible.any():
        ratio = (log_probs.detach()[eligible] - proposal_log_probs[eligible]).clamp(-20, 20).exp()
        pg = -(ratio * advantage[eligible] * log_probs[eligible]).mean()
    else:
        pg = log_probs.sum() * 0
    positive = rewards.clamp_min(0)
    weights = positive / positive.sum().clamp_min(torch.finfo(positive.dtype).tiny)
    imitation = -(weights * log_probs).sum()
    return pg + ei * imitation, {"policy_gradient": pg.detach(), "imitation": imitation.detach()}
