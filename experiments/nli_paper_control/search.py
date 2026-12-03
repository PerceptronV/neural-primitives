"""Frozen-network latent search. Only support I/O enters optimisation/selection."""
from __future__ import annotations

import time
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, seed_for

from .model import set_temperatures


def validate_search(config):
    if config['starts'] < 1 or config['chunk_size'] < 1 or config['steps'] < 2:
        raise ValueError('Positive starts/chunks and at least two gradient steps required')
    if config['learning_rate'] <= 0 or config['initial_std'] < 0:
        raise ValueError('Invalid search optimiser or initialisation')
    if config['annealing']['steps'] != config['steps']:
        raise ValueError('Search temperatures must anneal over the declared search steps')


@contextmanager
def frozen_networks(producer, consumer):
    networks = (producer, consumer)
    before = [module_hash(m) for m in networks]
    configs = [m.config for m in networks]
    modes = {m: m.training for net in networks for m in net.modules()}
    flags = {p: p.requires_grad for net in networks for p in net.parameters()}
    try:
        for p in flags:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in flags.items():
            p.requires_grad_(flag)
        for m, mode in modes.items():
            m.training = mode
        for m, config in zip(networks, configs):
            m.config = config
        if before != [module_hash(m) for m in networks]:
            raise RuntimeError('Search changed frozen network parameters or buffers')


def support_nll(consumer, support_x, support_y, program):
    """One sequence-summed, support-averaged NLL for each independent candidate."""
    candidates, supports = len(program.values), len(support_x)
    logits = consumer(support_x.repeat(candidates, 1),
                      program.index(torch.arange(candidates, device=support_x.device).repeat_interleave(supports)))
    loss = F.cross_entropy(logits.flatten(0, 1), support_y.repeat(candidates, 1).reshape(-1), reduction='none')
    return loss.reshape(candidates, supports, -1).sum(-1).mean(-1)


@torch.no_grad()
def score_embeddings(producer, consumer, embeddings, support_x, support_y):
    producer.eval()
    consumer.eval()
    program = producer.from_embeddings(embeddings)
    losses = support_nll(consumer, support_x, support_y, program)
    if not torch.isfinite(losses).all():
        raise FloatingPointError('Non-finite support candidate score')
    return program, losses


def search_support(producer, consumer, support_x, support_y, config, *, seed, progress=None):
    """No query argument exists. Optimise only pre-head latent embeddings."""
    validate_search(config)
    if support_x.ndim != 2 or support_x.shape != support_y.shape:
        raise ValueError('Expected matching support lists [examples, positions]')
    if not producer.config.sample_relaxed or not consumer.config.sample_relaxed:
        raise ValueError('Both networks must implement soft Gumbel sampling')
    device = support_x.device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    started = time.perf_counter()
    with frozen_networks(producer, consumer), torch.random.fork_rng(devices=devices):
        producer.eval(); consumer.eval()
        set_temperatures(producer, consumer, config['annealing'], config['steps'])
        with torch.no_grad():
            centre = producer.support_embeddings(support_x[None], support_y[None]).detach()
            direct, direct_loss = score_embeddings(producer, consumer, centre, support_x, support_y)
        best = {name: {'loss': float(direct_loss[0]), 'index': -1,
                       'values': direct.values[0].detach().clone(), 'embedding': centre[0].clone()}
                for name in ('direct', 'prior', 'search')}
        initial_scores, final_scores, traces = [], [], []
        for offset in range(0, config['starts'], config['chunk_size']):
            size = min(config['chunk_size'], config['starts'] - offset)
            chunk_seed = seed_for('nli-search-chunk-v1', seed, offset)
            torch.manual_seed(chunk_seed)
            embeddings = nn.Parameter(centre.expand(size, -1, -1).clone()
                                      + torch.randn(size, *centre.shape[1:], device=device) * config['initial_std'])
            set_temperatures(producer, consumer, config['annealing'], config['steps'])
            prior, scores = score_embeddings(producer, consumer, embeddings, support_x, support_y)
            initial_scores.append(scores.cpu())

            def retain(name, program, losses, offset=offset, embeddings=embeddings):
                index = int(losses.argmin())
                if float(losses[index]) < best[name]['loss']:
                    best[name] = {'loss': float(losses[index]), 'index': offset + index,
                                  'values': program.values[index].detach().clone(),
                                  'embedding': embeddings[index].detach().clone()}

            retain('prior', prior, scores)
            optimiser = torch.optim.Adam([embeddings], lr=config['learning_rate'])
            trace = []
            for step in range(1, config['steps'] + 1):
                temps = set_temperatures(producer, consumer, config['annealing'], step)
                producer.train(); consumer.train()  # Enables Gumbel, never weight updates.
                optimiser.zero_grad(set_to_none=True)
                program = producer.from_embeddings(embeddings)
                losses = support_nll(consumer, support_x, support_y, program)
                # Sum independent candidate losses: no chunk-dependent gradient scaling.
                loss = losses.sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite stochastic search objective')
                loss.backward()
                if embeddings.grad is None or not torch.isfinite(embeddings.grad).all():
                    raise FloatingPointError('Missing/non-finite latent gradient')
                if step in {1, config['steps']}:
                    trace.append({'step': step, 'temperatures': temps,
                                  'mean_sequence_nll': float(losses.detach().mean()),
                                  'latent_gradient_norm': float(embeddings.grad.norm())})
                optimiser.step()
            posterior, scores = score_embeddings(producer, consumer, embeddings, support_x, support_y)
            retain('search', posterior, scores)
            final_scores.append(scores.cpu())
            traces.append({'offset': offset, 'size': size, 'seed': chunk_seed, 'trace': trace})
            if progress:
                progress({'completed_starts': offset + size, 'total_starts': config['starts'],
                          'best_support_nll': {k: v['loss'] for k, v in best.items()},
                          'elapsed_seconds': time.perf_counter() - started})
        return {'programs': {k: v['values'].cpu() for k, v in best.items()},
                'embeddings': {k: v['embedding'].cpu() for k, v in best.items()},
                'support_nll': {k: v['loss'] for k, v in best.items()},
                'candidate_indices': {k: v['index'] for k, v in best.items()},
                'initial_support_nll': torch.cat(initial_scores), 'final_support_nll': torch.cat(final_scores),
                'trace': traces, 'seconds': time.perf_counter() - started,
                'costs': {'starts': config['starts'], 'steps_per_start': config['steps'],
                          'gradient_candidate_updates': config['starts'] * config['steps'],
                          'support_predictions': (config['starts'] * (config['steps'] + 2) + 1) * len(support_x),
                          'query_targets_used': 0}}


@torch.no_grad()
def execute_program(consumer, query_x, values, *, hard=False):
    consumer.eval()
    if hard and consumer.config.channel == "continuous":
        raise ValueError("Continuous controls have no hard-program projection")
    if hard:
        values = F.one_hot(values.argmax(-1), values.shape[-1]).to(values)
    values = values.to(query_x.device)[None].expand(len(query_x), -1, -1)
    program = Program(values, torch.ones(values.shape[:2], dtype=torch.bool, device=values.device), consumer.config.channel)
    return consumer(query_x, program).argmax(-1)
