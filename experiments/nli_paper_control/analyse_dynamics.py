"""Frozen historical checkpoints; run with their snapshotted source on PYTHONPATH."""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.nli_paper_control.data import checksum
from experiments.nli_paper_control.model import make_pair, set_temperatures
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.models.symbolic import SymbolicConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-uuid', required=True)
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == args.gpu_uuid
    root = Path(__file__).resolve().parents[2]
    lock = (root / 'runs' / f'.nli-{args.gpu_uuid}.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    running = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                      '--format=csv,noheader'], text=True)
    assert args.gpu_uuid not in running
    request = json.loads((args.run / 'request.json').read_text())
    for name, digest in request['source_hashes'].items():
        assert checksum(args.run / 'source' / name) == digest
    import experiments.nli_paper_control.model as model_module
    assert Path(model_module.__file__).resolve().is_relative_to((args.run / 'source').resolve())
    path = Path(__file__).with_name('dynamics.py')
    spec = importlib.util.spec_from_file_location('historical_dynamics_probe', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(request['config']['seed'])
    config = request['config']
    g, d = make_pair(SymbolicConfig(**config['model']), config['annealing'])
    initial = json.loads((args.run / 'initialisation.json').read_text())['fresh_hashes']
    assert module_hash(g) == initial['producer'] and module_hash(d) == initial['consumer']
    g.cuda().eval()
    d.cuda().eval()
    data = Path(request['data'])
    assert checksum(data / 'manifest.json') == request['data_manifest_sha256']
    manifest = json.loads((data / 'manifest.json').read_text())
    arrays = {}
    for name in ('x', 'y'):
        filename = f'train_fit.{name}.npy'
        assert checksum(data / filename) == manifest['checksums'][filename]
        arrays[name] = torch.from_numpy(np.load(data / filename))
    probe_config = {'seed': 20261202, 'episodes': 512, 'raw_states': 16,
                    'interpreter_temperature': 1.0}
    probe = module.DynamicsProbe(arrays, probe_config, args.output / 'probes', device='cuda')
    del arrays
    report = {'status': 'running', 'source_run': str(args.run), 'probe_config': probe_config,
              'request_sha256': checksum(args.run / 'request.json'),
              'script_sha256': checksum(Path(__file__)), 'probe_module_sha256': checksum(path),
              'checkpoints': {}, 'observations': []}
    points = [(0, None)] + [(step, args.run / f'recovery-{step:06d}.pt')
                           for step in range(10000, 100001, 10000)]
    points.append((63000, args.run / 'best-id-diagnostic.pt'))
    for update, checkpoint in sorted(points):
        if checkpoint:
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            assert saved['update'] == update
            g.load_state_dict(saved['producer'])
            d.load_state_dict(saved['consumer'])
            assert module_hash(g) == saved['producer_hash']
            assert module_hash(d) == saved['consumer_hash']
            report['checkpoints'][str(update)] = checksum(checkpoint)
            del saved
        set_temperatures(g, d, config['annealing'], update)
        before = module_hash(g), module_hash(d)
        result = probe.observe(g, d, update)
        assert before == (module_hash(g), module_hash(d))
        report['observations'].append({k: v for k, v in result.items() if k != 'symbol_metrics'})
        write_json(args.output / 'summary.json', report)
        print(json.dumps(report['observations'][-1]), flush=True)
    report['status'] = 'complete'
    write_json(args.output / 'summary.json', report)
    plt = use_headless()
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    series = report['observations'][1:]
    xs = [r['update'] / 1000 for r in series]
    axes[0].plot(xs, [100*r['programme_reassignment_fraction'] for r in series], 'o-')
    axes[0].set_ylabel('Programs reassigned (%)')
    axes[1].plot(xs, [r['behaviour_js_bits_non_skip_usage_weighted'] for r in series], 'o-')
    axes[1].set_ylabel('Symbol behaviour drift (JS bits)')
    for key in ('old_G_old_D', 'new_G_old_D', 'old_G_new_D', 'new_G_new_D'):
        axes[2].plot(xs, [100*r['cross_checkpoint_accuracy'][key] for r in series], 'o-', label=key)
    axes[2].set_ylabel('Fixed-probe exact accuracy (%)')
    axes[2].set_xlabel('Training updates (thousands)')
    axes[2].legend()
    fig.tight_layout()
    csv = [{**{k: v for k, v in row.items() if not isinstance(v, dict)},
            **row['cross_checkpoint_accuracy']} for row in series]
    save_figure(fig, args.output / 'code-and-meaning-drift',
                title='Historical 4x512: fixed training probes; interpreter temperature 1',
                data=csv, close=True)


if __name__ == '__main__':
    main()
