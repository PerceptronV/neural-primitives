"""Source-bound search pilot with atomic per-task evidence and stopped-run recovery."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from language_regularisation.common.provenance import environment, module_hash, seed_for, write_json
from language_regularisation.experiments.io import new_run
from language_regularisation.models.symbolic import SymbolicConfig

from .data import checksum, verify
from .model import make_pair, set_temperatures
from .run import snapshot, verify_sources
from .search import execute_program, search_support, validate_search

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ('direct', 'prior', 'search', 'hard_search')


def conditions(config):
    return CONDITIONS[:-1] if config.get('interface') == 'continuous' else CONDITIONS


def select_tasks(manifest, config):
    tasks = []
    order = config.get('partition_order', list(config['partitions']))
    if len(order) != len(set(order)) or set(order) != set(config['partitions']):
        raise ValueError('Partition order must contain every declared partition exactly once')
    exclusions = config.get('excluded_tasks', {})
    if not set(exclusions).issubset(config['partitions']):
        raise ValueError('Exclusions contain a foreign partition')
    for partition in order:
        count, total = config['partitions'][partition], manifest['counts'][partition]
        excluded = exclusions.get(partition, [])
        if (len(excluded) != len(set(excluded))
                or any(type(i) is not int or not 0 <= i < total for i in excluded)):
            raise ValueError('Excluded task indices must be unique and in range')
        if type(count) is not int or not 0 < count <= total - len(excluded):
            raise ValueError('Requested count exceeds available unexcluded tasks or is invalid')
        rng = np.random.default_rng(seed_for('nli-search-subset-v1', config.get('selection_seed', config['seed']), partition))
        pool = np.setdiff1d(np.arange(total), excluded) if excluded else total
        indices = sorted(rng.choice(pool, count, replace=False).tolist())
        tasks.extend({'partition': partition, 'index': index,
                      'seed': seed_for('nli-latent-search-v1', config['seed'], partition, index)} for index in indices)
    return tasks


def summary(records, config):
    rows = []
    for partition in config['partitions']:
        group = [r for r in records if r['partition'] == partition]
        for condition in conditions(config):
            correct = sum(r['scores'][condition]['correct'] for r in group)
            queries = sum(r['queries'] for r in group)
            rows.append({'partition': partition, 'condition': condition, 'episodes': len(group),
                         'correct': correct, 'queries': queries,
                         'exact_accuracy': correct / queries if queries else None})
    return {'rows': rows, 'completed_tasks': len(records),
            'declared_tasks': sum(config['partitions'].values()),
            'search_seconds': sum(r['search_seconds'] for r in records),
            'limitations': 'Fixed exploratory subsets; one checkpoint/search seed; shared within-task queries; no population or original-paper replication claim'}


def verify_record(out, record):
    for name, digest in record['files'].items():
        if checksum(out / name) != digest:
            raise ValueError('Recorded task file checksum mismatch')
    with np.load(out / record['array_file']) as arrays:
        for condition in record['scores']:
            correct = (arrays[f'{condition}_predictions'] == arrays['query_y']).all(-1)
            if int(correct.sum()) != record['scores'][condition]['correct']:
                raise ValueError('Independent query readback mismatch')
        initial, final = arrays['initial_support_nll'], arrays['final_support_nll']
        baseline = record['support_nll']['direct']
        for name, losses in [('prior', initial), ('search', final)]:
            index = int(losses.argmin()) if float(losses.min()) < baseline else -1
            if record['candidate_indices'][name] != index:
                raise ValueError('Candidate selection was not support-only minimum with earliest ties')
            expected = baseline if index == -1 else float(losses[index])
            if record['support_nll'][name] != expected:
                raise ValueError('Candidate support score mismatch')


def work(out, request):
    cfg = request['config']
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    verify_sources(request['source_hashes'])
    manifest = verify(request['data'])
    if checksum(Path(request['data']) / 'manifest.json') != request['data_manifest_sha256']:
        raise ValueError('Changed corpus manifest')
    if checksum(out / 'checkpoint.pt') != cfg['checkpoint_sha256']:
        raise ValueError('Changed checkpoint')
    checkpoint = torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=False)
    model_cfg = SymbolicConfig(**checkpoint['model_config'])
    if (model_cfg.channel == 'continuous') != (cfg.get('interface') == 'continuous'):
        raise ValueError('Search interface does not match checkpoint')
    producer, consumer = make_pair(model_cfg, checkpoint['config']['annealing'])
    producer.load_state_dict(checkpoint['producer']); consumer.load_state_dict(checkpoint['consumer'])
    producer.to(cfg['device']); consumer.to(cfg['device'])
    set_temperatures(producer, consumer, cfg['annealing'], cfg['steps'])
    before = [module_hash(producer), module_hash(consumer)]
    assert before == [checkpoint['producer_hash'], checkpoint['consumer_hash']]
    tasks = select_tasks(manifest, cfg)
    if tasks != request['tasks']:
        raise ValueError('Declared task identities changed')
    write_json(out / 'selection.json', tasks)
    records = []
    if request.get('resume_from'):
        old = Path(request['resume_from']); previous = json.loads((old / 'request.json').read_text())
        for key in ('config', 'source_hashes', 'data_manifest_sha256', 'tasks'):
            if previous[key] != request[key]:
                raise ValueError(f'Recovery identity mismatch: {key}')
        records = json.loads((old / 'records.json').read_text()) if (old / 'records.json').exists() else []
        if len(records) >= len(tasks):
            raise ValueError('Search already completed')
        for record, task in zip(records, tasks):
            if any(record[k] != task[k] for k in ('partition', 'index', 'seed')):
                raise ValueError('Recovery task prefix is not exact')
            verify_record(old, record)
            for name in record['files']:
                shutil.copyfile(old / name, out / name)
        write_json(out / 'recovery-inheritance.json', {'parent': str(old), 'complete_tasks': len(records),
            'last_parent_status': json.loads((old / 'status.json').read_text()),
            'censored_work': 'Any uncommitted task/chunks are retained in parent and recomputed; inherited task costs remain counted'})
    write_json(out / 'records.json', records)
    cache = {}
    torch.cuda.reset_peak_memory_stats()
    for task_number in range(len(records), len(tasks)):
        task = tasks[task_number]; partition, index = task['partition'], task['index']
        if partition not in cache:
            cache[partition] = {k: np.load(Path(request['data']) / f'{partition}.{k}.npy', mmap_mode='r') for k in ('x', 'y')}
        arrays = cache[partition]
        sx = torch.tensor(arrays['x'][index, :3].astype(np.int64) + 1, device=cfg['device'])
        sy = torch.tensor(arrays['y'][index, :3].astype(np.int64) + 1, device=cfg['device'])

        def progress(details, task_number=task_number, task=task):
            state = {'status': 'searching', 'pid': os.getpid(), 'task_number': task_number + 1,
                     'total_tasks': len(tasks), **task, **details,
                     'peak_cuda_mib': torch.cuda.max_memory_allocated() / 2**20}
            write_json(out / 'status.json', state)
            with (out / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(state) + '\n')
            print(json.dumps(state), flush=True)

        progress({'completed_starts': 0})
        result = search_support(producer, consumer, sx, sy, cfg, seed=task['seed'], progress=progress)
        # Query inputs/targets are first accessed AFTER support-only search/selection returns.
        qx = torch.tensor(arrays['x'][index, 3:].astype(np.int64) + 1, device=cfg['device'])
        qy = arrays['y'][index, 3:].astype(np.int16) + 1
        set_temperatures(producer, consumer, cfg['annealing'], cfg['steps'])
        saved = {'support_x': sx.cpu().numpy(), 'support_y': sy.cpu().numpy(),
                 'query_x': qx.cpu().numpy(), 'query_y': qy,
                 'initial_support_nll': result['initial_support_nll'].numpy(),
                 'final_support_nll': result['final_support_nll'].numpy()}
        scores = {}
        for condition in conditions(cfg):
            name = 'search' if condition == 'hard_search' else condition
            values = result['programs'][name]
            pred = execute_program(consumer, qx, values, hard=condition == 'hard_search').cpu().numpy()
            saved[f'{condition}_predictions'] = pred
            scores[condition] = {'correct': int((pred == qy).all(-1).sum()), 'token_accuracy': float((pred == qy).mean())}
        for name in ('direct', 'prior', 'search'):
            saved[f'{name}_values'] = result['programs'][name].numpy()
            saved[f'{name}_embeddings'] = result['embeddings'][name].numpy()
        stem = f'{partition}-{index:06d}'
        with (out / f'{stem}.npz.tmp').open('wb') as stream:
            np.savez_compressed(stream, **saved)
        (out / f'{stem}.npz.tmp').replace(out / f'{stem}.npz')
        write_json(out / f'{stem}-trace.json', result['trace'])
        record = {**task, 'scores': scores, 'queries': len(qy), 'support_nll': result['support_nll'],
                  'candidate_indices': result['candidate_indices'], 'search_seconds': result['seconds'],
                  'costs': result['costs'], 'array_file': f'{stem}.npz',
                  'files': {name: checksum(out / name) for name in (f'{stem}.npz', f'{stem}-trace.json')}}
        verify_record(out, record)
        records.append(record)
        write_json(out / 'records.json', records)
        write_json(out / 'summary.json', summary(records, cfg))
    verify_sources(request['source_hashes'])
    if before != [module_hash(producer), module_hash(consumer)]:
        raise RuntimeError('Search assessment changed model weights')
    from language_regularisation.analysis.figures import save_figure, use_headless
    result = summary(records, cfg)
    plt = use_headless(); fig, ax = plt.subplots(figsize=(9, 4))
    rows = result['rows']
    ax.bar(range(len(rows)), [r['exact_accuracy'] for r in rows])
    ax.set_xticks(range(len(rows)), [f"{r['partition']}\n{r['condition']}" for r in rows], rotation=30, ha='right')
    ax.set_ylabel('Exact list accuracy'); fig.tight_layout()
    save_figure(fig, out / 'accuracy', title='Support-only NLI latent search: fixed evaluation subsets', data=rows, close=True)
    write_json(out / 'verification.json', {'model_hashes_unchanged': before,
        'complete_task_identities': tasks, 'all_task_files_verified': True,
        'checkpoint_sha256': checksum(out / 'checkpoint.pt'), 'query_targets_used_in_search': 0})
    write_json(out / 'status.json', {'status': 'complete', 'pid': os.getpid(), **result,
                                   'peak_cuda_mib': torch.cuda.max_memory_allocated() / 2**20})


def after_training(training_out, training_request):
    """Run the declared search under the existing worker/GPU lock after training.

    Persist a standalone source-bound search namespace so an interrupted search
    can use the ordinary stopped-search recovery path without retraining.
    """
    training_out = Path(training_out).resolve()
    checkpoint_path = training_out / 'checkpoint.pt'
    cfg = dict(training_request['config']['post_training_search'])
    for key in ('gpu_uuid', 'device', 'interface'):
        cfg[key] = training_request['config'][key]
    cfg.update(checkpoint=str(checkpoint_path), checkpoint_sha256=checksum(checkpoint_path))
    if training_request['config'].get('preflight_only'):
        cfg.update(partitions={'val_id': 2}, partition_order=['val_id'], starts=8, chunk_size=4,
                   steps=2, annealing={**cfg['annealing'], 'steps': 2})
        cfg.pop('excluded_tasks', None)
        cfg.pop('exclusion_source', None)
    validate_search(cfg)
    data = Path(training_request['data'])
    manifest = verify(data)
    tasks = select_tasks(manifest, cfg)
    out = new_run(training_out / 'search')
    shutil.copyfile(checkpoint_path, out / 'checkpoint.pt')
    for name, expected in training_request['source_hashes'].items():
        source = training_out / 'source' / name
        if checksum(source) != expected:
            raise ValueError('Training snapshot changed before queued search')
        destination = out / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    request = {'config': cfg, 'source_hashes': training_request['source_hashes'],
               'data': str(data), 'data_manifest_sha256': training_request['data_manifest_sha256'],
               'tasks': tasks, 'environment': environment(), 'resume_from': None,
               'lock_file': training_request['lock_file']}
    write_json(out / 'request.json', request)
    write_json(out / 'config.json', cfg)
    write_json(out / 'launch.json', {'pid': os.getpid(), 'gpu_uuid': cfg['gpu_uuid'],
               'execution': 'same parent worker after complete training, existing GPU lock retained',
               'launched_unix': time.time()})
    write_json(training_out / 'campaign-status.json', {'status': 'searching', 'pid': os.getpid(), 'search': str(out)})
    torch.cuda.empty_cache()
    work(out, request)
    write_json(out / 'exit.json', {'exit_code': 0, 'pid': os.getpid()})
    write_json(training_out / 'campaign-status.json', {'status': 'complete', 'pid': os.getpid(), 'search': str(out)})


def launch(config_path, output, preflight=False, resume_from=None):
    config_path = Path(config_path).resolve(); cfg = json.loads(config_path.read_text())
    if preflight:
        cfg.update(partitions={'val_id': 2}, starts=512, preflight=True)
        for key in ('partition_order', 'excluded_tasks', 'exclusion_source'):
            cfg.pop(key, None)
    validate_search(cfg)
    data = (ROOT / cfg['data']).resolve(); checkpoint_path = (ROOT / cfg['checkpoint']).resolve()
    if checksum(checkpoint_path) != cfg['checkpoint_sha256']:
        raise ValueError('Wrong trained checkpoint')
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    for name, digest in ckpt['source_hashes'].items():
        if checksum(checkpoint_path.parent / 'source' / name) != digest:
            raise ValueError('Training source snapshot changed')
        # Shared architecture/data code must remain compatible with trained weights.
        architecture = name.startswith('src/') or name in {'experiments/nli_paper_control/model.py', 'experiments/nli_paper_control/data.py'}
        if architecture and checksum(ROOT / name) != digest:
            raise ValueError('Current architecture/data differs from trained source')
    manifest = verify(data)
    tasks = select_tasks(manifest, cfg)
    if cfg.get('exclusion_source'):
        origin = ROOT / cfg['exclusion_source']['path']
        if checksum(origin) != cfg['exclusion_source']['sha256']:
            raise ValueError('Pilot exclusion manifest changed')
        prior = json.loads(origin.read_text())
        expected = {p: sorted(t['index'] for t in prior if t['partition'] == p) for p in cfg['partitions']}
        if expected != cfg['excluded_tasks']:
            raise ValueError('Declared exclusions differ from all pilot task identities')
    if checksum(data / 'manifest.json') != ckpt['data_manifest_sha256']:
        raise ValueError('Foreign corpus')
    running = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if cfg['gpu_uuid'] in running:
        raise RuntimeError('Requested GPU is occupied')
    if resume_from:
        resume_from = Path(resume_from).resolve()
        parent = json.loads((resume_from / 'launch.json').read_text())
        command = Path(f"/proc/{parent['pid']}/cmdline")
        if command.exists() and str(resume_from).encode() in command.read_bytes():
            raise RuntimeError('Parent search worker is alive')
    out = new_run(Path(output).resolve())
    shutil.copyfile(checkpoint_path, out / 'checkpoint.pt')
    request = {'config': cfg, 'source_hashes': snapshot(out, config_path), 'data': str(data),
               'data_manifest_sha256': checksum(data / 'manifest.json'), 'tasks': tasks,
               'environment': environment(), 'resume_from': str(resume_from) if resume_from else None,
               'lock_file': str(ROOT / 'runs' / f".nli-{cfg['gpu_uuid']}.lock")}
    write_json(out / 'request.json', request); write_json(out / 'config.json', cfg)
    write_json(out / 'status.json', {'status': 'launching'})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=cfg['gpu_uuid'], PYTHONPATH=f'{out / "source"}:{out / "source/src"}', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    command = [sys.executable, '-m', 'experiments.nli_paper_control.search_run', 'worker', '--output', str(out)]
    with (out / 'worker.log').open('w') as log:
        process = subprocess.Popen(command, cwd=out / 'source', env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    info = {'pid': process.pid, 'command': command, 'gpu_uuid': cfg['gpu_uuid'], 'launched_unix': time.time()}
    write_json(out / 'launch.json', info); print(json.dumps(info, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['launch', 'worker'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args()
    if args.command == 'launch':
        launch(args.config, args.output, args.preflight, args.resume_from)
        return
    out = args.output.resolve(); request = json.loads((out / 'request.json').read_text())
    if os.environ.get('CUDA_VISIBLE_DEVICES') != request['config']['gpu_uuid']:
        raise ValueError('Incorrect GPU visibility')
    if json.loads((out / 'config.json').read_text()) != request['config']:
        raise ValueError('Effective config changed')
    with Path(request['lock_file']).open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            work(out, request)
            write_json(out / 'exit.json', {'exit_code': 0})
        except BaseException as error:
            write_json(out / 'status.json', {'status': 'failed', 'pid': os.getpid(), 'error': repr(error)})
            write_json(out / 'exit.json', {'exit_code': 1, 'error': repr(error)})
            raise


if __name__ == '__main__':
    main()
