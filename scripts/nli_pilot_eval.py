"""Exact-list evaluation and support-only latent search for the small NLI pilot."""
import torch


# A candidate uses four list examples in the differentiable search objective.
_CANDIDATES_PER_BATCH = 256


def _programs(model, embeddings):
    return model.logits(embeddings).softmax(-1)


def _support_scores(model, x, y, programs, tau=None):
    """Return support NLL and number of completely correct lists per candidate."""
    tasks, candidates, slots, symbols = programs.shape
    supports, length = x.shape[1:]
    flat_programs = programs[:, :, None].expand(-1, -1, supports, -1, -1)
    inputs = x[:, None].expand(-1, candidates, -1, -1).reshape(-1, length)
    log_probs = model.interpret(inputs, flat_programs.reshape(-1, slots, symbols), tau)
    log_probs = log_probs.reshape(tasks, candidates, supports, length, -1)
    targets = y[:, None].expand(-1, candidates, -1, -1)
    nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(-1).mean(-1)
    matches = (log_probs.detach().argmax(-1) == targets).all(-1).sum(-1)
    return nll, matches


@torch.no_grad()
def _retain(best, model, x, y, embeddings, offset):
    tasks, candidates, slots, width = embeddings.shape
    programs = _programs(model, embeddings.reshape(-1, slots, width)).reshape(tasks, candidates, slots, -1)
    nll, support_correct = _support_scores(model, x, y, programs)
    if not nll.isfinite().all():
        raise FloatingPointError('Non-finite deterministic latent search score')
    rows = torch.arange(tasks, device=x.device)
    losses, indices = nll.min(1)
    chosen = {
        'nll': losses,
        'program': programs[rows, indices],
        'correct': support_correct[rows, indices],
        'index': offset + indices,
    }
    if best is None:
        return chosen
    better = losses < best['nll']
    return {k: torch.where(better.reshape((-1,) + (1,) * (v.ndim - 1)), v, best[k])
            for k, v in chosen.items()}


def _search(model, x, y, starts, steps):
    """Choose candidates using support pairs alone; no query inputs or targets."""
    with torch.no_grad():
        centre = model.encode(x, y).detach()
        direct = _retain(None, model, x, y, centre[:, None], -1)
    tasks, slots, width = centre.shape
    prior = None
    refined = None
    chunk = max(1, _CANDIDATES_PER_BATCH // tasks)
    for offset in range(0, starts, chunk):
        count = min(chunk, starts - offset)
        initial = centre[:, None] + 7.5 * torch.randn(
            tasks, count, slots, width, device=x.device, dtype=centre.dtype)
        prior = _retain(prior, model, x, y, initial, offset)
        with torch.enable_grad():
            e = initial.detach().requires_grad_(True)
            optimiser = torch.optim.Adam([e], lr=0.1)
            for step in range(steps):
                logits = model.logits(e.reshape(-1, slots, width))
                tau = 1.0 - 0.9 * step / max(steps - 1, 1)
                # Equivalent to softmax((logits + standard Gumbel) / tau).
                programs = torch.nn.functional.gumbel_softmax(logits, tau=tau, hard=False)
                nll, _ = _support_scores(model, x, y, programs.reshape(tasks, count, slots, -1), tau)
                # Sum because Adam updates each candidate's embeddings independently.
                optimiser.zero_grad(set_to_none=True)
                e.grad, = torch.autograd.grad(nll.sum(), e)
                if not e.grad.isfinite().all():
                    raise FloatingPointError('Non-finite latent search gradient')
                optimiser.step()
        refined = _retain(refined, model, x, y, e.detach(), offset)
    return [direct, prior, refined]


@torch.no_grad()
def _query_predictions(model, x, programs):
    return model.interpret(x, programs, None).argmax(-1)


def evaluate(model, bank, seed, *, search_tasks, starts, steps):
    """Evaluate all direct queries and the first search_tasks cases in each depth.

    Each bank item is (x, y) with shape [episodes, 5, 10]. Positions 0..3
    provide the only search evidence. Position 4 is the independent query.
    Ties prefer direct, then prior, then refined. Prior accuracy includes direct
    as a fallback. All published programs are relaxed and scored without noise.
    """
    if search_tasks < 0 or (search_tasks and (starts < 1 or steps < 1)):
        raise ValueError('Search requires positive numbers of starts and steps')
    if not bank:
        raise ValueError('Empty evaluation bank')
    device = next(iter(bank.values()))[0].device
    modes = {module: module.training for module in model.modules()}
    by_depth = {}
    settings = dict(seed=int(seed), search_tasks=int(search_tasks), starts=int(starts), steps=int(steps),
                    init_std=7.5, adam_lr=.1, g_temperatures=[1., .1], d_temperatures=[1., .1],
                    schedule="linear", final_readout="deterministic relaxed at temperature one",
                    candidates_per_batch=_CANDIDATES_PER_BATCH, selection='minimum deterministic support NLL',
                    selection_order=['direct', 'prior', 'refined'])
    try:
        model.eval()
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(seed)
            for depth in sorted(bank):
                x, y = bank[depth]
                if x.shape != y.shape or x.ndim != 3 or x.shape[1] != 5 or x.device != device or y.device != device:
                    raise ValueError('Expected common-device [episodes,5,length] input and target banks')
                result = dict(direct_n=len(x), direct_correct=0, search_n=min(search_tasks, len(x)),
                              matched_direct_correct=0, prior_correct=0, refined_only_correct=0, search_correct=0,
                              support_fit_tasks=0, query_correct_among_support_fits=0, tasks=[])
                by_depth[str(depth)] = result
                with torch.no_grad():
                    for offset in range(0, len(x), 256):
                        xx, yy = x[offset:offset+256], y[offset:offset+256]
                        program = _programs(model, model.encode(xx[:, :4], yy[:, :4]))
                        exact = (_query_predictions(model, xx[:, 4], program) == yy[:, 4]).all(-1)
                        result['direct_correct'] += int(exact.sum())
                batch_size = max(1, _CANDIDATES_PER_BATCH // max(1, min(starts, 32)))
                for offset in range(0, result['search_n'], batch_size):
                    end = min(offset + batch_size, result['search_n'])
                    sx, sy = x[offset:end, :4], y[offset:end, :4]
                    candidates = _search(model, sx, sy, starts, steps)
                    losses = torch.stack([v['nll'] for v in candidates], 1)
                    winners = losses.argmin(1)
                    prior_winners = losses[:, :2].argmin(1)
                    # Only now access query inputs, and score them after choosing.
                    query_x, query_y = x[offset:end, 4], y[offset:end, 4]
                    predictions = torch.stack([_query_predictions(model, query_x, v['program'])
                                               for v in candidates], 1)
                    exact = (predictions == query_y[:, None]).all(-1)
                    rows = torch.arange(end - offset, device=device)
                    success = exact[rows, winners]
                    support_counts = torch.stack([v['correct'] for v in candidates], 1)
                    fit = support_counts[rows, winners] == sx.shape[1]
                    result['matched_direct_correct'] += int(exact[:, 0].sum())
                    result['prior_correct'] += int(exact[rows, prior_winners].sum())
                    result['refined_only_correct'] += int(exact[:, 2].sum())
                    result['search_correct'] += int(success.sum())
                    result['support_fit_tasks'] += int(fit.sum())
                    result['query_correct_among_support_fits'] += int((fit & success).sum())
                    indices = torch.stack([v['index'] for v in candidates], 1).tolist()
                    for i, (winner, loss, counts, hits, ids, pred) in enumerate(zip(
                            winners.tolist(), losses.tolist(), support_counts.tolist(), exact.tolist(),
                            indices, predictions[rows, winners].tolist(), strict=True)):
                        result['tasks'].append(dict(index=offset+i, winner=settings['selection_order'][winner],
                                                    support_nll=loss, exact_support_lists=counts,
                                                    query_exact=hits, candidate_indices=ids, selected_prediction=pred))
    finally:
        for module, training in modes.items():
            module.training = training
    return dict(settings=settings, by_depth=by_depth)
