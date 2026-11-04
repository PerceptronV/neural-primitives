"""Five validation episodes with frozen-program execution traces and standalone HTML."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, seed_for, write_json
from language_regularisation.experiments.io import new_run
from language_regularisation.models.symbolic import SymbolicConfig

from .data import checksum, verify
from .model import make_pair, set_temperatures
from .run import snapshot, verify_sources
from .search import search_support, support_nll

ROOT = Path(__file__).resolve().parents[2]
OPERATIONS = [('R1', 'Rotate left by 1'), ('R3', 'Rotate left by 3'), ('V', 'Reverse'),
              ('I1', 'Increment by 1 (mod 100)'), ('I3', 'Increment by 3 (mod 100)')]
MODES = ('direct', 'prior', 'search', 'hard_search')


def select_examples(labels, catalogue, seed):
    """Operation-stratified validation selection, never conditioned on predictions."""
    selected = []
    for operation, title in OPERATIONS:
        ids = [r['id'] for r in catalogue if r['witness'] == [operation] and r['minimum_depth'] == 1]
        pool = np.flatnonzero(np.isin(labels, ids))
        if len(pool) == 0:
            raise ValueError(f'No validation examples for {operation}')
        rng = np.random.default_rng(seed_for('nli-validation-report-v1', seed, operation))
        index = int(rng.choice(pool))
        selected.append({'index': index, 'operation': operation, 'title': title})
    return selected


@torch.no_grad()
def execution_trace(consumer, query_x, values):
    """Observe actual readout calls, then reconstruct their exact soft skip gates."""
    if consumer.training or consumer.config.categorical_state != 'soft':
        raise ValueError('Trace requires deterministic evaluation with soft categorical states')
    values = values.to(query_x.device)[None].expand(len(query_x), -1, -1)
    mask = torch.ones(values.shape[:2], dtype=torch.bool, device=values.device)
    program = Program(values, mask, 'relaxed')
    captured = []
    handle = consumer.readout.register_forward_hook(lambda _m, _args, result: captured.append(result.detach().clone()))
    try:
        native = consumer(query_x, program)
    finally:
        handle.remove()
    if len(captured) != values.shape[1]:
        raise RuntimeError('Readout count differs from program length')
    state = F.one_hot(query_x, consumer.config.observation_vocab).to(consumer.embedding)
    states = [state]
    for step, logits in enumerate(captured):
        candidate = (logits / consumer.config.temperature).softmax(-1)
        skip = values[:, step, consumer.config.skip_id, None, None]
        state = skip * state + (1 - skip) * candidate
        states.append(state)
    reconstructed = state.clamp_min(1e-9).log()
    if not torch.equal(native, reconstructed):
        raise RuntimeError('Captured trace endpoint does not equal actual interpreter output')
    return torch.stack(states).cpu().numpy(), torch.stack(captured).cpu().numpy(), native.argmax(-1).cpu().numpy()


def render_html(payload, template):
    encoded = json.dumps(payload, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    if template.count('__REPORT_DATA__') != 1:
        raise ValueError('Expected one report data placeholder')
    return template.replace('__REPORT_DATA__', encoded)


def generate(config_path, output, selection_seed):
    config_path = Path(config_path).resolve(); cfg = json.loads(config_path.read_text())
    if os.environ.get('CUDA_VISIBLE_DEVICES') != cfg['gpu_uuid']:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to the declared GPU UUID')
    running = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if cfg['gpu_uuid'] in running:
        raise RuntimeError('Declared GPU is occupied')
    with (ROOT / 'runs' / f".nli-{cfg['gpu_uuid']}.lock").open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
        checkpoint_path = ROOT / cfg['checkpoint']; data = ROOT / cfg['data']
        if checksum(checkpoint_path) != cfg['checkpoint_sha256']:
            raise ValueError('Checkpoint identity changed')
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        for name, digest in checkpoint['source_hashes'].items():
            if checksum(checkpoint_path.parent / 'source' / name) != digest:
                raise ValueError('Training source binding changed')
            if (name.startswith('src/') or name.endswith('/model.py')) and checksum(ROOT / name) != digest:
                raise ValueError('Architecture differs from trained checkpoint')
        manifest = verify(data)
        if checksum(data / 'manifest.json') != checkpoint['data_manifest_sha256']:
            raise ValueError('Checkpoint corpus binding changed')
        x = np.load(data / 'val_id.x.npy', mmap_mode='r'); y = np.load(data / 'val_id.y.npy', mmap_mode='r')
        catalogue = json.loads((data / 'functions.evaluator.json').read_text())
        selected = select_examples(np.load(data / 'val_id.evaluator.npy'), catalogue, selection_seed)
        out = new_run(Path(output).resolve())
        hashes = snapshot(out, config_path)
        template = Path(__file__).with_suffix('.html')
        relative = template.relative_to(ROOT)
        shutil.copyfile(template, out / 'source' / relative)
        hashes[str(relative)] = checksum(template)
        write_json(out / 'request.json', {'config': cfg, 'selection_seed': selection_seed, 'selection': selected,
            'source_hashes': hashes, 'checkpoint_sha256': cfg['checkpoint_sha256'],
            'manifest_sha256': checksum(data / 'manifest.json'), 'partition': 'val_id',
            'selection_rule': 'One uniformly drawn task per named operation; no success filtering'})
        producer, consumer = make_pair(SymbolicConfig(**checkpoint['model_config']), checkpoint['config']['annealing'])
        producer.load_state_dict(checkpoint['producer']); consumer.load_state_dict(checkpoint['consumer'])
        producer.to(cfg['device']); consumer.to(cfg['device'])
        producer.eval(); consumer.eval()
        set_temperatures(producer, consumer, cfg['annealing'], cfg['steps'])
        before = [module_hash(producer), module_hash(consumer)]
        assert before == [checkpoint['producer_hash'], checkpoint['consumer_hash']]
        payload = {'title': 'Inside five NLI programs', 'partition': 'ID validation',
            'checkpoint_sha256': cfg['checkpoint_sha256'], 'checkpoint_update': checkpoint['update'],
            'selection_seed': selection_seed, 'model_seed': checkpoint['seed'],
            'producer_temperature': .5, 'interpreter_temperature': .5,
            'search': {k: cfg[k] for k in ('starts', 'steps', 'initial_std', 'learning_rate', 'seed')},
            'corpus_validation_tasks': manifest['counts']['val_id'], 'examples': []}
        npz = {}; audit = []
        for number, item in enumerate(selected):
            index = item['index']; sx = torch.tensor(x[index, :3].astype(np.int64) + 1, device=cfg['device'])
            sy = torch.tensor(y[index, :3].astype(np.int64) + 1, device=cfg['device'])
            task_seed = seed_for('nli-latent-search-v1', cfg['seed'], 'val_id', index)

            def progress(details, number=number, index=index):
                state = {'status': 'searching', 'example': number + 1, 'index': index, **details}
                write_json(out / 'status.json', state)
                print(json.dumps(state), flush=True)

            result = search_support(producer, consumer, sx, sy, cfg, seed=task_seed, progress=progress)
            # No held-out query/target enters search or selection.
            qx = torch.tensor(x[index, 3:].astype(np.int64) + 1, device=cfg['device'])
            qy = y[index, 3:].astype(np.int16) + 1
            example = {**item, 'search_seed': task_seed, 'support_x': x[index, :3].tolist(),
                'support_y': y[index, :3].tolist(), 'query_x': x[index, 3:].tolist(),
                'query_y': y[index, 3:].tolist(), 'methods': {}, 'search_seconds': result['seconds']}
            set_temperatures(producer, consumer, cfg['annealing'], cfg['steps']); consumer.eval()
            for mode in MODES:
                name = 'search' if mode == 'hard_search' else mode
                values = result['programs'][name]
                if mode == 'hard_search':
                    values = F.one_hot(values.argmax(-1), values.shape[-1]).to(values)
                states, logits, prediction = execution_trace(consumer, qx, values)
                # Independent endpoint/prefix execution checks every captured state.
                for stop in range(1, values.shape[0] + 1):
                    v = values[:stop].to(cfg['device'])[None].expand(len(qx), -1, -1)
                    p = Program(v, torch.ones(v.shape[:2], dtype=torch.bool, device=v.device), 'relaxed')
                    with torch.no_grad():
                        expected = consumer(qx, p).cpu().numpy()
                    np.testing.assert_allclose(np.log(np.maximum(states[stop], 1e-9)), expected, rtol=1e-6, atol=2e-6)
                with torch.no_grad():
                    v = values.to(cfg['device'])[None]
                    p = Program(v, torch.ones(v.shape[:2], dtype=torch.bool, device=v.device), 'relaxed')
                    fit = float(support_nll(consumer, sx, sy, p)[0])
                exact = (prediction == qy).all(-1).tolist()
                example['methods'][mode] = {'program': values.tolist(), 'states': states.transpose(1, 0, 2, 3).tolist(),
                    'prediction': (prediction.astype(np.int16) - 1).tolist(), 'exact': exact,
                    'candidate_index': result['candidate_indices'][name], 'support_sequence_nll': fit}
                npz[f'e{number}_{mode}_states'] = states; npz[f'e{number}_{mode}_logits'] = logits
                npz[f'e{number}_{mode}_program'] = values.numpy(); npz[f'e{number}_{mode}_prediction'] = prediction
                audit.append({'example': number, 'index': index, 'mode': mode, 'exact_queries': sum(exact),
                              'queries': len(qy), 'native_endpoint_exact': True, 'all_four_prefixes_verified': True})
            npz[f'e{number}_initial_support_nll'] = result['initial_support_nll'].numpy()
            npz[f'e{number}_final_support_nll'] = result['final_support_nll'].numpy()
            for name in ('direct', 'prior', 'search'):
                scores = result['initial_support_nll'] if name == 'prior' else result['final_support_nll']
                if name != 'direct':
                    expected = int(scores.argmin()) if float(scores.min()) < result['support_nll']['direct'] else -1
                    assert expected == result['candidate_indices'][name]
            write_json(out / f'example-{number + 1}-search-trace.json', result['trace'])
            payload['examples'].append(example)
        if before != [module_hash(producer), module_hash(consumer)]:
            raise RuntimeError('Report inference changed network weights')
        verify_sources(hashes)
        write_json(out / 'report.json', payload)
        np.savez_compressed(out / 'full-traces.npz', **npz)
        html = render_html(payload, template.read_text())
        (out / 'index.html').write_text(html)
        write_json(out / 'verification.json', {'frozen_model_hashes': before, 'trace_checks': audit,
            'files': {name: checksum(out / name) for name in ('index.html', 'report.json', 'full-traces.npz')},
            'no_query_targets_used_for_search': True, 'selection_unfiltered_by_outcome': True})
        write_json(out / 'status.json', {'status': 'complete', 'examples': len(selected),
            'held_out_queries': 15, 'methods': list(MODES), 'html': str(out / 'index.html')})
        print(json.dumps({'html': str(out / 'index.html'), 'checks': audit}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/nli_paper_control/search_gumbel_v1.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selection-seed', type=int, default=20261104)
    args = parser.parse_args()
    generate(args.config, args.output, args.selection_seed)


if __name__ == '__main__':
    main()
