"""Exact-accuracy grid of historical G_phi/D_theta checkpoints on fixed probes.

Run with the historical run's frozen source on PYTHONPATH. CPU only: this does
not contend with active training or occupy the GPU reserved by the user.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.nli_paper_control.data import checksum
from experiments.nli_paper_control.model import make_pair, set_temperatures
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash, write_json
from language_regularisation.models.symbolic import SymbolicConfig


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--historical-probes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    base, history, out = args.training.resolve(), args.historical_probes.resolve(), args.output.resolve()
    request = json.loads((base / 'request.json').read_text())
    old_summary = json.loads((history / 'summary.json').read_text())
    assert old_summary['status'] == 'complete'
    assert checksum(base / 'request.json') == old_summary['request_sha256']
    for name, digest in request['source_hashes'].items():
        assert checksum(base / 'source' / name) == digest
    import experiments.nli_paper_control.model as model_module
    assert Path(model_module.__file__).resolve().is_relative_to(base / 'source')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / 'plot-source.py')
    evidence = np.load(history / 'probes/evidence.npz')
    x, y = torch.from_numpy(evidence['x']).long(), torch.from_numpy(evidence['y']).long()
    assert x.shape == y.shape == (512, 4, 20)
    data = Path(request['data'])
    assert checksum(data / 'manifest.json') == request['data_manifest_sha256']
    manifest = json.loads((data / 'manifest.json').read_text())
    for name, values in [('x', x), ('y', y)]:
        filename = f'train_fit.{name}.npy'
        assert checksum(data / filename) == manifest['checksums'][filename]
        original = np.load(data / filename, mmap_mode='r')[evidence['training_indices']]
        assert np.array_equal(original.astype('int64') + 1, values.numpy())
    config = request['config']
    torch.manual_seed(config['seed'])
    g, d = make_pair(SymbolicConfig(**config['model']), config['annealing'])
    initial = json.loads((base / 'initialisation.json').read_text())['fresh_hashes']
    assert (module_hash(g), module_hash(d)) == (initial['producer'], initial['consumer'])
    g.eval()
    d.eval()
    steps = list(range(0, 90001, 10000))
    codes, interpreter_states, interpreter_hashes, checkpoint_hashes = {}, {}, {}, {}
    for step in steps:
        if step:
            path = base / f'recovery-{step:06d}.pt'
            checkpoint_hashes[str(step)] = checksum(path)
            assert checkpoint_hashes[str(step)] == old_summary['checkpoints'][str(step)]
            payload = torch.load(path, map_location='cpu', weights_only=False)
            assert payload['update'] == step
            g.load_state_dict(payload['producer'])
            d.load_state_dict(payload['consumer'])
            assert module_hash(g) == payload['producer_hash']
            assert module_hash(d) == payload['consumer_hash']
            del payload
        set_temperatures(g, d, config['annealing'], step)
        cached = np.load(history / 'probes' / f'probe-{step:06d}.npz')
        inferred = g(x[:, :3], y[:, :3]).values.argmax(-1)
        assert np.array_equal(inferred.numpy(), cached['codes']), f'CPU/GPU generator mismatch at {step}'
        codes[step] = inferred
        interpreter_states[step] = copy.deepcopy(d.state_dict())
        interpreter_hashes[step] = module_hash(d)
    report = {'status': 'running', 'training_run': str(base),
              'historical_probe_source': str(history), 'device': 'cpu', 'threads': args.threads,
              'generator_updates': steps, 'interpreter_updates': steps,
              'probe_episodes': 512, 'queries_per_episode': 1,
              'training_probe_seed': 20261202, 'interpreter_temperature': 1.0,
              'hard_programs': True, 'soft_states': True, 'gumbel_noise': False,
              'source_sha256': checksum(Path(__file__)),
              'evidence_sha256': checksum(history / 'probes/evidence.npz'),
              'historical_summary_sha256': checksum(history / 'summary.json'),
              'checkpoint_sha256': checkpoint_hashes,
              'zero_update': 'Original untrained seed0 initialisation; hashes verified',
              'generator_cpu_ids_match_original_gpu_ids': True, 'cells': [],
              'cpu_gpu_prediction_checks': []}
    expected = y[:, 3].numpy()
    predictions = np.zeros((10, 10, 512, 20), dtype='uint8')
    correct = np.zeros((10, 10, 512), dtype=bool)
    tick = time.perf_counter()
    for j, dstep in enumerate(steps):
        d.load_state_dict(interpreter_states[dstep])
        d.config = replace(d.config, temperature=1.0)
        for i, gstep in enumerate(steps):
            parts = []
            for start in range(0, len(x), 128):
                ids = codes[gstep][start:start+128]
                values = F.one_hot(ids, config['model']['alphabet_size']).float()
                program = Program(values, torch.ones(ids.shape, dtype=torch.bool), g.config.channel)
                parts.append(d(x[start:start+128, 3], program).argmax(-1).numpy().astype('uint8'))
            predictions[i, j] = np.concatenate(parts)
            correct[i, j] = (predictions[i, j] == expected).all(-1)
            report['cells'].append({'generator_update': gstep, 'interpreter_update': dstep,
                                    'correct': int(correct[i, j].sum()), 'queries': len(x),
                                    'accuracy_percent': float(100 * correct[i, j].mean())})
        assert module_hash(d) == interpreter_hashes[dstep]
        write_json(out / 'summary.json', report)
        print(json.dumps({'interpreter_update': dstep,
                          'accuracy_by_generator_percent': (100*correct[:, j].mean(-1)).tolist(),
                          'elapsed_seconds': time.perf_counter()-tick}), flush=True)
    # Compare all overlapping historical GPU predictions, not merely aggregate accuracy.
    step_index = {s: i for i, s in enumerate(steps)}
    for observation in old_summary['observations']:
        new = observation['update']
        old = observation['comparison_update']
        if new not in step_index:
            continue
        cached = np.load(history / 'probes' / f'probe-{new:06d}.npz')
        pairs = [('current_predictions', new, new)]
        if old in step_index:
            pairs += [('old_G_old_D', old, old), ('new_G_old_D', new, old),
                      ('old_G_new_D', old, new), ('new_G_new_D', new, new)]
        for name, gs, ds in pairs:
            mismatch = int(np.count_nonzero(predictions[step_index[gs], step_index[ds]] != cached[name]))
            report['cpu_gpu_prediction_checks'].append({'generator_update': gs,
                'interpreter_update': ds, 'artifact': f'probe-{new:06d}.npz:{name}',
                'differing_output_positions': mismatch})
    # No silent replacement of CPU results by selected cached GPU cells.
    report['all_overlapping_gpu_predictions_identical'] = all(
        r['differing_output_positions'] == 0 for r in report['cpu_gpu_prediction_checks'])
    artifact = out / 'predictions.npz'
    np.savez_compressed(artifact, generator_updates=steps, interpreter_updates=steps,
                        predictions=predictions, correct=correct, expected=expected,
                        training_indices=evidence['training_indices'],
                        generator_codes=torch.stack([codes[s] for s in steps]).numpy())
    saved = np.load(artifact)
    assert np.array_equal((saved['predictions'] == saved['expected']).all(-1), saved['correct'])
    report['predictions_sha256'] = checksum(artifact)
    report['elapsed_seconds'] = time.perf_counter()-tick
    report['status'] = 'complete'
    write_json(out / 'summary.json', report)
    plt = use_headless()
    from matplotlib.patches import Rectangle
    values = 100 * correct.mean(-1)
    fig, ax = plt.subplots(figsize=(12.5, 11))
    im = ax.imshow(values, vmin=0, vmax=100, cmap='viridis', interpolation='nearest')
    ticks = [f'{s//1000}k' for s in steps]
    ax.set_xticks(range(10), ticks)
    ax.set_yticks(range(10), ticks)
    ax.set_xlabel(r'Interpreter $D_{\theta}$ checkpoint (training updates)', labelpad=12)
    ax.set_ylabel(r'Generator $G_{\phi}$ checkpoint (training updates)', labelpad=12)
    ax.set_xticks(np.arange(-.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
    ax.grid(False)
    ax.grid(which='minor', color='white', linewidth=.5, alpha=.55)
    ax.tick_params(which='minor', bottom=False, left=False)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f'{values[i,j]:.2f}', ha='center', va='center',
                    fontsize=10, color='white' if values[i,j] < 48 else 'black')
        ax.add_patch(Rectangle((i-.5, i-.5), 1, 1, fill=False,
                               edgecolor='#ff8c42', linewidth=1.8))
    bar = fig.colorbar(im, ax=ax, fraction=.045, pad=.035)
    bar.set_label('Exact query accuracy (%)')
    fig.text(.5, .04, '512 fixed training probes · Hard programs / soft states · No Gumbel noise\n'
             'Interpreter evaluation temperature fixed at 1 · Orange outlines: same-checkpoint pairs\n'
             '0k = untrained initialisation · Original 4×512 run, not the new penalty run',
             ha='center', fontsize=10)
    fig.subplots_adjust(bottom=.17, top=.90, left=.12, right=.88)
    save_figure(fig, out / 'generator-interpreter-heatmap',
                title='Cross-checkpoint task accuracy: original 4×512 NLI', data=report['cells'])
    fig.savefig(out / 'generator-interpreter-heatmap.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(json.dumps({'status': 'complete', 'all_overlapping_gpu_predictions_identical':
                       report['all_overlapping_gpu_predictions_identical'],
                       'cpu_gpu_checks': len(report['cpu_gpu_prediction_checks'])}), flush=True)


if __name__ == '__main__':
    main()
