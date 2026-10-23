"""Original-objective controls, kept outside task-only joint training."""

import torch


def token_reuse_loss(program):
    """Expected unique symbols over batch AND slots, Appendix H interpretation."""
    if program.channel == "continuous":
        raise ValueError("Token reuse is undefined for genuine continuous controls")
    probabilities = program.diagnostics.get("probabilities", program.values)
    active = probabilities * program.mask[..., None]
    return (1 - (1 - active).flatten(0, 1).prod(0)).sum()


def leave_one_out(producer, consumer, support_x, support_y, *, pad_id=0, reuse_weight=1e-5):
    """Every fold induces from the other examples; only held-out outputs supervise."""
    count = support_x.shape[1]
    if count < 2:
        raise ValueError("Leave-one-out requires at least two I/O examples")
    losses = []
    for fold in range(count):
        keep = [i for i in range(count) if i != fold]
        code = producer(support_x[:, keep], support_y[:, keep])
        logits = consumer(support_x[:, fold], code)
        nll = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), support_y[:, fold].flatten(), ignore_index=pad_id
        )
        losses.append(nll + reuse_weight * token_reuse_loss(code))
    return torch.stack(losses).mean()
