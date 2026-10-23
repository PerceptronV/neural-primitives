"""Support-only, deterministic length and candidate selection."""

import torch


def select_lengths(losses, exact, coefficient):
    if losses.ndim != 2 or exact.shape != losses.shape or coefficient <= 0:
        raise ValueError("Invalid length selection inputs")
    lengths = torch.arange(1, losses.shape[1] + 1, device=losses.device)
    scores = losses.detach() * coefficient**lengths
    chosen = scores.argmin(-1) + 1
    # min over exact lengths, with a sentinel for examples lacking an exact prefix.
    exact_lengths = torch.where(exact, lengths[None, :], lengths[-1] + 1).min(-1).values
    return torch.where(exact.any(-1), exact_lengths, chosen)


def select_candidates(losses, lengths):
    if losses.ndim != 2 or lengths.shape != losses.shape or not torch.isfinite(losses).all():
        raise ValueError("Invalid candidate scores")
    # Stable lexicographic order: loss, length, original support index.
    best = torch.zeros(losses.shape[0], dtype=torch.long, device=losses.device)
    rows = torch.arange(losses.shape[0], device=losses.device)
    for candidate in range(1, losses.shape[1]):
        previous_loss, previous_length = losses[rows, best], lengths[rows, best]
        better = (losses[:, candidate] < previous_loss) | (
            (losses[:, candidate] == previous_loss) & (lengths[:, candidate] < previous_length)
        )
        best = torch.where(better, candidate, best)
    return best


def per_example_nll(logits, target, pad_id):
    loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    valid = target.ne(pad_id)
    return (loss * valid).sum(-1) / valid.sum(-1).clamp_min(1)
