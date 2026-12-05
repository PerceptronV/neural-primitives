"""Timed two-model development comparison on the author lab's Comp-I generator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from nli_pilot_eval import evaluate
from nli_pilot_models import PilotModel

BATCH = 128
SEEDS = (0, 1, 2)
LR = 0.001
UPSTREAM_COMMIT = '2edac827b21bfa02513bc9445aa3eba76dddf9cc'
SEARCH_ARGUMENTS = dict(search_tasks=192, starts=128, steps=64)
PREFLIGHT_SEARCH = dict(search_tasks=8, starts=64, steps=32)


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def train_one(arm, upstream, out, train, bank, seed, updates, preflight):
    torch.manual_seed(47200 + seed)
    model = PilotModel(arm, upstream).cuda()
    sampler = torch.Generator(device='cuda').manual_seed(32910 + seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    model.train()
    started = time.monotonic()
    history = []
    rates = []
    seen = torch.zeros(len(train[0]), dtype=torch.bool, device='cuda')
    for step in range(1, updates + 1):
        if step == 31:
            torch.cuda.synchronize()
            speed_start = time.monotonic()
        progress = (step - 1) / max(1, updates - 1)
        tau_g = 8.0 + (0.1 - 8.0) * progress
        tau_d = 2.0 + (0.1 - 2.0) * progress
        optimiser.param_groups[0]['lr'] = LR * 0.5 * (1 + np.cos(np.pi * progress))
        idx = torch.randint(len(train[0]), (BATCH,), generator=sampler, device='cuda')
        seen[idx] = True
        xx, yy = train[0][idx], train[1][idx]
        scores = model.logits(model.encode(xx[:, :-1], yy[:, :-1]))
        program = F.gumbel_softmax(scores, tau=tau_g, hard=False, dim=-1)
        logp = model.interpret(xx[:, -1], program, tau_d)
        nll = -logp.gather(-1, yy[:, -1, :, None]).squeeze(-1).sum(-1).mean()
        prob = scores.softmax(-1).clamp(1e-7, 1-1e-7)
        reuse = (1 - torch.log1p(-prob).sum(dim=(0, 1)).exp()).sum()
        loss = nll + 1e-5 * reuse
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        if step % 500 == 0 or step == updates:
            if not torch.isfinite(loss.detach()).item():
                raise FloatingPointError(f'loss is nonfinite at update {step}')
            item = dict(update=step, loss=loss.item(), elapsed_seconds=time.monotonic()-started)
            if not preflight:
                if step == updates or step % 2000 == 0:
                    model.eval()
                    with torch.no_grad():
                        check = evaluate(model, {'1':bank['1']}, 52600+seed,
                                         search_tasks=0, starts=0, steps=0)
                    item['id'] = check['by_depth']['1']['direct_correct']
                    model.train()
                history.append(item)
                write(out/'progress.json', dict(arm=arm, seed=seed, **item))
        if step == updates:
            torch.cuda.synchronize()
            rates.append((time.monotonic()-speed_start)/(step-30))
    train_seconds = time.monotonic() - started
    model.eval()
    if not preflight:
        torch.save(dict(arm=arm, seed=seed, updates=updates, state_dict=model.state_dict()),
                   out/f'seed-{seed}.pt')
        write(out/'progress.json', dict(arm=arm, seed=seed, update=updates, phase='scoring'))
    eval_start = time.monotonic()
    search_args = PREFLIGHT_SEARCH if preflight else SEARCH_ARGUMENTS
    result = evaluate(model, bank, 52600+seed, **search_args)
    torch.cuda.synchronize()
    return dict(arm=arm, seed=seed, updates=updates, train_seconds=train_seconds,
                step_seconds=rates[-1], eval_seconds=time.monotonic()-eval_start,
                parameters=sum(p.numel() for p in model.parameters()),
                unique_train_episodes=int(seen.sum()), history=history, evaluation=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=['lab','local'])
    parser.add_argument('out', type=Path)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--updates', type=int, required=True)
    args = parser.parse_args()
    upstream = Path('runs/nli-author-source-20261205').resolve()
    run = args.out.resolve()
    assert subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip() == UPSTREAM_COMMIT
    out = run/('preflight' if args.preflight else 'training')/args.arm
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.backends.mha.set_fastpath_enabled(False)
    data_file = run/'data.npz'
    with np.load(data_file) as data:
        def split(key):
            return tuple(torch.as_tensor(data[f'{key}_{v}'].astype(np.int64),device='cuda') for v in ('x','y'))
        train = split('train')
        bank = {str(depth):split(f'd{depth}') for depth in range(1,5)}
    seeds = (12,) if args.preflight else SEEDS
    write(out/'settings.json', dict(arm=args.arm, batch_size=BATCH, updates=args.updates, seeds=seeds,
                                    upstream=UPSTREAM_COMMIT, search=PREFLIGHT_SEARCH if args.preflight else SEARCH_ARGUMENTS,
                                    data_sha256=hashlib.sha256(data_file.read_bytes()).hexdigest(),
                                    lr=LR, train_size=len(train[0]), device=torch.cuda.get_device_name(0)))
    for seed in seeds:
        result = train_one(args.arm, upstream, out, train, bank, seed, args.updates, args.preflight)
        write(out/f'seed-{seed}.json', result)
        print(seed, result['train_seconds'], result['eval_seconds'], flush=True)
    write(out/'progress.json', dict(phase='complete', arm=args.arm, seeds=seeds))


if __name__ == '__main__':
    main()
