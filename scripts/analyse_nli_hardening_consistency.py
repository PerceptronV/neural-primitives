"""Frozen-source CPU retrospective: native hard codes and fixed-state consistency.

Each run is evaluated in a child process using its own source snapshot. The
coordinator builds shared, deduplicated input/code banks within matched groups.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def worker(args):
    import torch
    from torch.nn import functional as F

    import experiments.nli_paper_control.model as models
    from language_regularisation.common.interfaces import Program
    from language_regularisation.common.provenance import module_hash
    from language_regularisation.models.symbolic import SymbolicConfig

    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.set_grad_enabled(False)
    root = args.plan.resolve().parent
    plan = read(args.plan)
    run = next(r for r in plan['runs'] if r['id'] == args.run_id)
    folder = Path(run['folder'])
    assert Path(models.__file__).resolve().is_relative_to(folder / 'source')
    assert digest(folder / 'request.json') == run['request_sha256']
    request = read(folder / 'request.json')
    for name, expected in request['source_hashes'].items():
        assert digest(folder / 'source' / name) == expected
    assert digest(plan['probe_evidence']) == plan['probe_evidence_sha256']
    # Every included categorical run shares the same original training corpus.
    assert request['data_manifest_sha256'] == plan['data_manifest_sha256']
    cfg = run['config']
    torch.manual_seed(cfg['seed'])
    model_cfg = SymbolicConfig(**cfg['model'])
    g, d = (models.make_pair(model_cfg, cfg.get('annealing'))
            if 'annealing' in inspect.signature(models.make_pair).parameters
            else models.make_pair(model_cfg))
    g.eval()
    d.eval()
    if not run['continuation']:
        initial = read(folder / 'initialisation.json')['fresh_hashes']
        assert module_hash(g) == initial['producer'] and module_hash(d) == initial['consumer']
    initial_g, initial_d = copy.deepcopy(g.state_dict()), copy.deepcopy(d.state_dict())
    evidence = np.load(plan['probe_evidence'])
    x, y = torch.tensor(evidence['x']).long(), torch.tensor(evidence['y']).long()
    dest = root / run['id']
    dest.mkdir(exist_ok=True)
    checkpoint_hashes = {}

    def load(point):
        step = point['step']
        if point['path']:
            path = Path(point['path'])
            checksum = digest(path)
            if step == 0:
                assert checksum == request['parent_sha256']
            checkpoint_hashes[str(step)] = checksum
            state = torch.load(path, map_location='cpu', weights_only=False)
            if step:
                assert state.get('additional_update', state['update']) == step
            assert state['data_manifest_sha256'] == request['data_manifest_sha256']
            g.load_state_dict(state['producer'])
            d.load_state_dict(state['consumer'])
            assert module_hash(g) == state['producer_hash']
            assert module_hash(d) == state['consumer_hash']
        else:
            g.load_state_dict(initial_g)
            d.load_state_dict(initial_d)
        annealing = cfg.get('annealing')
        if annealing:
            fraction = max(step - 1, 0) / (annealing['steps'] - 1)
            ts = {name: a['start'] * (a['end']/a['start'])**fraction
                  for name, a in ((n, annealing[n]) for n in ('producer','interpreter'))}
        else:
            ts = {'producer': model_cfg.temperature, 'interpreter': model_cfg.temperature}
        g.config = replace(g.config, temperature=ts['producer'])
        d.config = replace(d.config, temperature=1.)
        return ts

    if args.phase == 'encode':
        records, codes = [], []
        for point in run['checkpoints']:
            ts = load(point)
            values = g(x[:, :3], y[:, :3])
            ids = values.values.argmax(-1).numpy()
            p = values.diagnostics['probabilities']
            entropy = -(p * p.clamp_min(1e-30).log2()).sum(-1)
            records.append({'step': point['step'], 'temperatures': ts,
                            'mean_max_probability': float(p.max(-1).values.mean()),
                            'mean_entropy_bits': float(entropy.mean()),
                            'normalised_entropy': float(entropy.mean()/np.log2(model_cfg.alphabet_size)),
                            'active_symbols': len(np.unique(ids)),
                            'all_skip_programmes': int((ids==model_cfg.skip_id).all(-1).sum()),
                            'distinct_programmes': len(np.unique(ids, axis=0))})
            codes.append(ids)
            print(json.dumps({'run': run['id'], 'encoded': point['step']}), flush=True)
        np.savez_compressed(dest / 'encodings.npz', steps=[p['step'] for p in run['checkpoints']],
                            codes=np.stack(codes), training_indices=evidence['training_indices'])
        write(dest / 'encodings.json', {'status': 'complete', 'records': records,
               'checkpoint_sha256': checkpoint_hashes,
               'source_module': str(Path(models.__file__).resolve()),
               'source_model_sha256': digest(Path(models.__file__))})
        return
    encoded = np.load(dest / 'encodings.npz')
    encoding_report = read(dest / 'encodings.json')
    bank = np.load(root / f'bank-{run["group"]}.npz')
    queries = torch.tensor(bank['inputs']).long()
    ids = torch.tensor(bank['codes']).long()
    predictions = []
    for point in run['checkpoints']:
        ts = load(point)
        if point['path']:
            assert checkpoint_hashes[str(point['step'])] == encoding_report['checkpoint_sha256'][str(point['step'])]
        before = module_hash(d)
        output = []
        for start in range(0, len(queries), 128):
            v = F.one_hot(ids[start:start+128], model_cfg.alphabet_size).float()
            program = Program(v, torch.ones(v.shape[:2], dtype=torch.bool), model_cfg.channel)
            output.append(d(queries[start:start+128], program).argmax(-1).numpy().astype('uint8'))
        predictions.append(np.concatenate(output))
        assert module_hash(d) == before
        print(json.dumps({'run': run['id'], 'evaluated': point['step'], 'bank_size': len(queries)}), flush=True)
    predictions = np.stack(predictions)
    # Map own checkpoint programs into the common bank for anchored-bank sensitivity.
    lookup = {(int(e), tuple(z)): i for i,(e,z) in enumerate(zip(bank['episode_index'], bank['codes']))}
    native_indices = np.array([[lookup[(e, tuple(z))] for e,z in enumerate(row)] for row in encoded['codes']])
    native_prediction = np.stack([predictions[k, indices] for k,indices in enumerate(native_indices)])
    native_correct = (native_prediction == y[:,3].numpy()).all(-1)
    result = dest / 'outputs.npz'
    np.savez_compressed(result, steps=encoded['steps'], predictions=predictions,
                        native_bank_indices=native_indices, native_predictions=native_prediction,
                        native_correct=native_correct)
    write(dest / 'evaluation.json', {'status': 'complete', 'evaluation_interpreter_temperature': 1.,
          'bank_pairs': len(queries), 'bank_sha256': digest(root/f'bank-{run["group"]}.npz'),
          'checkpoint_sha256': checkpoint_hashes, 'outputs_sha256': digest(result),
          'no_model_mutation': True, 'device': 'cpu'})


def coordinate(args):
    root = args.plan.resolve().parent
    plan = read(args.plan)
    script = Path(__file__).resolve()
    shutil_target = root / 'analysis-source.py'
    shutil_target.write_bytes(script.read_bytes())
    plan['analysis_source_sha256'] = digest(script)
    write(args.plan, plan)

    def launch(run, phase):
        folder = Path(run['folder'])
        dest = root/run['id']
        dest.mkdir(exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='4', PYTHONPATH=f'{folder/"source"}:{folder/"source/src"}')
        cmd = [sys.executable, str(script), '--phase', phase, '--plan', str(args.plan.resolve()),
               '--run-id', run['id']]
        with (dest/f'{phase}.log').open('w') as log:
            result = subprocess.run(cmd, check=False, cwd=folder/'source', env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{run["id"]} {phase} failed; see preserved log')
        print(json.dumps({'finished':phase, 'run':run['id']}), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda run:launch(run,'encode'), plan['runs']))
    evidence = np.load(plan['probe_evidence'])
    query = evidence['x'][:,3]
    assert len(np.unique(query,axis=0)) == len(query)
    for group in sorted({r['group'] for r in plan['runs']}):
        members = [r for r in plan['runs'] if r['group']==group]
        unique = {}
        for run in members:
            data = np.load(root/run['id']/'encodings.npz')
            for row in data['codes']:
                for episode,z in enumerate(row):
                    unique.setdefault((episode,tuple(z)), (episode,z))
        episodes = np.array([v[0] for v in unique.values()])
        codes = np.stack([v[1] for v in unique.values()])
        np.savez_compressed(root/f'bank-{group}.npz', inputs=query[episodes], codes=codes,
                            episode_index=episodes, expected=evidence['y'][episodes,3])
        write(root/f'bank-{group}.json', {'members':[r['id'] for r in members],
              'pairs':len(codes), 'all_skip_pairs':int((codes==0).all(-1).sum()),
              'selection':'all distinct input/code pairs from all captured10k checkpoints; no query-label selection'})
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda run:launch(run,'evaluate'), plan['runs']))
    write(root/'execution-status.json', {'status':'complete','runs':len(plan['runs']),
                                        'finished_unix':time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['coordinate','encode','evaluate'],default='coordinate')
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--run-id')
    args=parser.parse_args()
    if args.phase=='coordinate':
        coordinate(args)
    else:
        worker(args)


if __name__=='__main__':
    main()
