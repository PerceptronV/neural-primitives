"""Matched fresh NLI generators with direct or full-lifetime teaching gradients."""
import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.nli_paper_control.data import checksum
from experiments.nli_paper_control.model import NormalisedNLIProducer, set_temperatures
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.models.symbolic import SymbolicConfig
from language_regularisation.models.symbolic.shared.consumers import CategoricalConsumer


def query(reader, weights, generator, batch, relaxed=False):
    x, y = batch
    program = generator(x[:, :3], y[:, :3])
    if not relaxed:
        p = program.values
        hard = F.one_hot(p.argmax(-1), p.shape[-1]).to(p.dtype)
        program = Program(hard + (p - p.detach()), program.mask, program.channel)
    scores = functional_call(reader, weights, (x[:, 3], program))
    return F.nll_loss(scores.flatten(0, 1), y[:, 3].flatten()), scores


def inner_step(reader, weights, generator, batch, rate, graph, relaxed=False):
    loss, _ = query(reader, weights, generator, batch, relaxed)
    grads = torch.autograd.grad(loss, tuple(weights.values()), create_graph=graph)
    return {k: w - rate * g for (k, w), g in zip(weights.items(), grads, strict=True)}


def leaves(weights):
    return {k: w.detach().to('cuda').requires_grad_() for k, w in weights.items()}


def add_grad(parameters, gradients):
    for p, g in zip(parameters, gradients, strict=True):
        if p.grad is None:
            p.grad = g.detach().clone()
        else:
            p.grad.add_(g.detach())


def prepare_step(reader, generator, life, index, cfg):
    if 'annealing' in cfg:
        step = (max(1, life) - 1) * cfg['horizon'] + index + 1
        set_temperatures(generator, reader, cfg['annealing'], step)
        # Paired arms and segment replay consume identical support and query noise.
        torch.cuda.manual_seed(cfg['gumbel_seed'] + step)


def local_graph(reader, initial, generator, support, queries, start, stop, cfg, total, life=1):
    weights = initial
    objective = 0.
    for t in range(start, stop):
        prepare_step(reader, generator, life, t, cfg)
        weights = inner_step(reader, weights, generator, support[t], cfg['inner_lr'], True, 'annealing' in cfg)
        loss, _ = query(reader, weights, generator, queries[t], 'annealing' in cfg)
        objective = objective + loss / total
    return weights, objective


def trajectory(arm, reader, generator, support, queries, cfg, output, life, block):
    total = len(support)
    weights = leaves(dict(reader.named_parameters()))
    snapshots = {}
    gparams = tuple(generator.parameters())
    values = []
    generator.zero_grad(set_to_none=True)
    for t in range(total):
        if arm == 'full' and t % block == 0:
            snapshots[t] = {k: v.detach().cpu() for k, v in weights.items()}
        # Use the same numerical SGD path for both arms and replay.
        prepare_step(reader, generator, life, t, cfg)
        weights = leaves(inner_step(reader, weights, generator, support[t], cfg['inner_lr'], True, 'annealing' in cfg))
        with torch.set_grad_enabled(arm == 'reset'):
            loss, scores = query(reader, weights, generator, queries[t], 'annealing' in cfg)
            if arm == 'reset':
                add_grad(gparams, torch.autograd.grad(loss / total, gparams))
        target = queries[t][1][:, 3]
        correct = (scores.detach().argmax(-1) == target).all(-1).sum().item()
        values.append((loss.item(), correct))
        if (t + 1) % 100 == 0:
            write_json(output/'progress.json', dict(lifetime=life, phase='forward', step=t+1, horizon=total))
    if arm == 'full':
        # Replay each SGD segment and propagate its terminal adjoint into the
        # preceding segment. Every query and every update contributes to dL/dG.
        expected_end = {k: v.detach().cpu() for k, v in weights.items()}
        adjoint = None
        for start in reversed(list(snapshots)):
            initial = leaves(snapshots[start])
            stop = min(start + block, total)
            end, objective = local_graph(reader, initial, generator, support, queries, start, stop, cfg, total, life)
            if any(not torch.equal(v.detach(), expected_end[k].to(v.device)) for k,v in end.items()):
                raise RuntimeError(f'SGD replay divergence at {start}:{stop}')
            outs = (objective,)
            vec = (None,)
            if adjoint is not None:
                outs += tuple(end.values())
                vec += adjoint
            derivatives = torch.autograd.grad(outs, (*initial.values(), *gparams), grad_outputs=vec)
            adjoint = derivatives[:len(initial)]
            add_grad(gparams, derivatives[len(initial):])
            expected_end = snapshots.pop(start)
            if start % 100 == 0:
                write_json(output/'progress.json', dict(lifetime=life, phase='backward', remaining=start, horizon=total))
    if not np.isfinite(values).all():
        raise FloatingPointError('Non-finite query metrics')
    return values, weights


def sample(arrays, rng, steps, batch_size):
    indices = rng.integers(len(arrays[0]), size=(steps, batch_size))
    x, y = [torch.as_tensor(a[indices].astype(np.int64) + 1, device='cuda') for a in arrays]
    return list(zip(x, y, strict=True))


def direct_reference(reader, generator, support, queries, cfg, out):
    params = tuple(generator.parameters())
    _, loss = local_graph(reader, leaves(dict(reader.named_parameters())), generator,
                          support, queries, 0, len(support), cfg, len(support))
    reference = torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)])
    trajectory('full', reader, generator, support, queries, cfg, out, 0, 2)
    actual = torch.cat([p.grad.flatten() for p in params])
    relative_error = ((actual - reference).norm() / reference.norm()).item()
    if not relative_error < 2e-5:
        raise RuntimeError(f'Gradient verification failed: {relative_error}')
    trajectory('reset', reader, generator, support, queries, cfg, out, 0, 2)
    direct = torch.cat([p.grad.flatten() for p in params])
    difference = ((actual - direct).norm() / actual.norm()).item()
    if not difference > 1e-6:
        raise RuntimeError('Teaching gradient missing in reference check')
    write_json(out/'gradient-check.json', dict(steps=len(support), block=2, relative_error=relative_error,
                                              relative_difference_from_reset=difference))


def main(args):
    cfg = json.loads(args.config.read_text())
    if os.environ.get('CUDA_VISIBLE_DEVICES') != cfg['gpu_uuid'] or torch.cuda.device_count()!=1:
        raise RuntimeError('Wrong CUDA binding')
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(cfg['generator_seed'])
    base = json.loads(args.model_config.read_text())
    relaxed = 'gumbel_seed' in cfg
    model = SymbolicConfig(**base['model'])
    if relaxed:
        cfg['annealing'] = base['annealing']
        assert cfg['lifetimes'] * cfg['horizon'] == cfg['annealing']['steps']
        assert model.channel == 'relaxed' and model.sample_relaxed and model.categorical_state == 'soft'
    else:
        model = replace(model, temperature=cfg['temperature'])
    generator = NormalisedNLIProducer(model).cuda().eval()
    adam = torch.optim.Adam(generator.parameters(), lr=cfg['outer_lr'])
    manifest = json.loads((args.data/'manifest.json').read_text())
    data = {}
    for partition in ['train_fit','train_outer_query','val_id']:
        paths = [args.data / f'{partition}.{s}.npy' for s in ['x','y']]
        for path in paths:
            assert checksum(path)==manifest['checksums'][path.name]
        data[partition] = [np.load(p, mmap_mode='r') for p in paths]
    write_json(args.out/'initial.json', dict(generator=module_hash(generator), data_manifest=checksum(args.data/'manifest.json'),
                                            config=cfg, arm=args.arm, inherited_updates=0, pid=os.getpid()))
    valid = sample(data['val_id'], np.random.default_rng(cfg['validation_seed']), 16, cfg['batch'])
    start = time.monotonic()
    with sdpa_kernel(SDPBackend.MATH):
        for life in range(cfg['lifetimes']):
            torch.manual_seed(cfg['reader_seed'] + life)
            reader = CategoricalConsumer(model).cuda().eval()
            generator.train(relaxed)
            reader.train(relaxed)
            entry = dict(lifetime=life+1, reader_initial=module_hash(reader), generator_initial=module_hash(generator))
            rng = np.random.default_rng(cfg['batch_seed'] + life)
            support = sample(data['train_fit'], rng, cfg['horizon'], cfg['batch'])
            queries = sample(data['train_outer_query'], rng, cfg['horizon'], cfg['batch'])
            if life == 0 and args.arm == 'full':
                direct_reference(reader, generator, support[:6], queries[:6], cfg, args.out)
            torch.cuda.reset_peak_memory_stats()
            values, final_reader = trajectory(args.arm, reader, generator, support, queries, cfg, args.out, life+1, cfg['block'])
            # Evaluate the actual trained D with the same G as in its lifetime.
            norm = torch.nn.utils.clip_grad_norm_(generator.parameters(), cfg['clip'], error_if_nonfinite=True)
            if norm.item() == 0:
                raise RuntimeError('Zero generator gradient')
            generator.eval()
            reader.eval()
            if relaxed:
                entry['initial_temperatures'] = set_temperatures(generator,reader,cfg['annealing'],life*cfg['horizon']+1)
                entry['final_temperatures'] = set_temperatures(generator,reader,cfg['annealing'],(life+1)*cfg['horizon'])
            with torch.no_grad():
                valid_losses, valid_matches = [], []
                for batch in valid:
                    loss, scores = query(reader, final_reader, generator, batch, relaxed)
                    valid_losses.append(loss.item())
                    valid_matches.append((scores.argmax(-1)==batch[1][:,3]).all(-1).sum().item())
            adam.step()
            entry.update(outer_gradient_norm=norm.item(), generator_final=module_hash(generator),
                         mean_query_nll=float(np.mean(values,axis=0)[0]),
                         query_exact=sum(v[1] for v in values)/(len(values)*cfg['batch']),
                         validation_nll=float(np.mean(valid_losses)), validation_correct=sum(valid_matches),
                         validation_queries=len(valid)*cfg['batch'], peak_mib=torch.cuda.max_memory_allocated()/2**20,
                         elapsed_seconds=time.monotonic()-start)
            np.savez_compressed(args.out/f'curve-{life+1:03d}.npz', nll=np.array([v[0] for v in values]),
                                correct=np.array([v[1] for v in values]), batch=cfg['batch'])
            tmp = args.out/'checkpoint.tmp'
            torch.save(dict(generator=generator.state_dict(), adam=adam.state_dict(), completed_lifetimes=life+1,
                            config=cfg, arm=args.arm),tmp)
            tmp.replace(args.out/'checkpoint.pt')
            write_json(args.out/f'lifetime-{life+1:03d}.json',entry)
            if life==0 and cfg.get('arms', ['reset','full']) == ['reset','full']:
                # Both exact-length pilot lifetimes must pass before more training.
                gate=args.out.parent/'pilot-verified.json'
                while not gate.exists():
                    if (args.out.parent/'failure.json').exists():
                        raise RuntimeError('Paired pilot failed')
                    time.sleep(2)
    write_json(args.out/'complete.json', entry)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--model-config',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--arm',choices=['reset','full'],required=True)
    opts=parser.parse_args()
    try:
        main(opts)
    except BaseException as e:
        write_json(opts.out/'failure.json',dict(error=repr(e)))
        raise
