"""Same-input/same-program output consistency, separate from task correctness."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from language_regularisation.analysis.figures import save_figure, use_headless


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def draw(values, steps, destination, *, title, ylabel, footer, rows):
    plt = use_headless()
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(12.5, 11))
    im = ax.imshow(values, vmin=0, vmax=100, cmap='viridis', interpolation='nearest')
    ticks = [f'{s//1000}k' for s in steps]
    ax.set_xticks(range(len(steps)), ticks)
    ax.set_yticks(range(len(steps)), ticks)
    ax.set_xlabel(r'Interpreter $D_{\theta_j}$ checkpoint (training updates)', labelpad=12)
    ax.set_ylabel(ylabel, labelpad=12)
    ax.set_xticks(np.arange(-.5, len(steps), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(steps), 1), minor=True)
    ax.grid(False)
    ax.grid(which='minor', color='white', linewidth=.5, alpha=.55)
    ax.tick_params(which='minor', bottom=False, left=False)
    for i in range(len(steps)):
        for j in range(len(steps)):
            ax.text(j, i, f'{values[i,j]:.2f}', ha='center', va='center', fontsize=10,
                    color='white' if values[i,j] < 48 else 'black')
        ax.add_patch(Rectangle((i-.5, i-.5), 1, 1, fill=False,
                               edgecolor='#ff8c42', linewidth=1.8))
    bar = fig.colorbar(im, ax=ax, fraction=.045, pad=.035)
    bar.set_label('Identical complete output lists (%)')
    fig.text(.5, .04, footer, ha='center', fontsize=10)
    fig.subplots_adjust(bottom=.17, top=.90, left=.12, right=.88)
    save_figure(fig, destination, title=title, data=rows)
    fig.savefig(destination.with_suffix('.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base, out = args.grid.resolve(), args.output.resolve()
    summary = json.loads((base / 'summary.json').read_text())
    assert summary['status'] == 'complete'
    assert digest(base / 'predictions.npz') == summary['predictions_sha256']
    evidence_file = Path(summary['historical_probe_source']) / 'probes/evidence.npz'
    assert digest(evidence_file) == summary['evidence_sha256']
    evidence = np.load(evidence_file)
    saved = np.load(base / 'predictions.npz')
    predictions, codes = saved['predictions'], saved['generator_codes']
    steps = saved['generator_updates']
    assert np.array_equal(steps, saved['interpreter_updates'])
    assert predictions.shape == (10, 10, 512, 20) and codes.shape == (10, 512, 4)
    assert np.array_equal(saved['training_indices'], evidence['training_indices'])
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / 'plot-source.py')
    # Original axes: row i fixes z=G_i(S); compare D_j(x,z) to D_i(x,z).
    reference = predictions[np.arange(len(steps)), np.arange(len(steps))]
    conditional_matches = (predictions == reference[:, None]).all(-1)
    conditional = conditional_matches.mean(-1) * 100
    assert np.all(np.diag(conditional) == 100)
    conditional_rows = [{'generator_update': int(steps[i]),
                         'reference_interpreter_update': int(steps[i]),
                         'comparison_interpreter_update': int(steps[j]),
                         'matching_outputs': int(conditional_matches[i,j].sum()),
                         'pairs': 512, 'consistency_percent': float(conditional[i,j])}
                        for i in range(10) for j in range(10)]
    # Pure interpreter comparison: exactly the same fixed input/code bank in every cell.
    # Deduplicate identical input/code pairs so stable codes across many G snapshots
    # are not over-weighted. No query labels or correctness enter bank selection.
    query = evidence['x'][:, 3]
    unique = {}
    for g in range(10):
        for episode in range(512):
            key = (tuple(query[episode]), tuple(codes[g, episode]))
            if key not in unique:
                unique[key] = (g, episode)
            else:
                old_g, old_episode = unique[key]
                assert np.array_equal(predictions[g, :, episode],
                                      predictions[old_g, :, old_episode])
    bank_indices = np.array(list(unique.values()), dtype='int64')
    bank_outputs = np.stack([predictions[g, :, e] for g, e in bank_indices], axis=1)
    bank_codes = np.stack([codes[g, e] for g, e in bank_indices])
    bank_inputs = np.stack([query[e] for _, e in bank_indices])
    matches = (bank_outputs[:, None] == bank_outputs[None, :]).all(-1)
    consistency = matches.mean(-1) * 100
    non_skip = (bank_codes != 0).any(-1)
    non_skip_consistency = matches[:, :, non_skip].mean(-1) * 100
    assert np.array_equal(consistency, consistency.T)
    assert np.all(np.diag(consistency) == 100)
    rows = [{'reference_interpreter_update': int(steps[i]),
             'comparison_interpreter_update': int(steps[j]),
             'matching_outputs': int(matches[i,j].sum()),
             'pairs': len(bank_indices), 'consistency_percent': float(consistency[i,j])}
            for i in range(10) for j in range(10)]
    np.savez_compressed(out / 'consistency.npz', updates=steps,
                        generator_conditioned_matches=conditional_matches,
                        generator_conditioned_consistency_percent=conditional,
                        bank_generator_episode_indices=bank_indices, bank_inputs=bank_inputs,
                        bank_codes=bank_codes, bank_outputs=bank_outputs,
                        fixed_bank_matches=matches, fixed_bank_consistency_percent=consistency,
                        non_skip_fixed_bank_consistency_percent=non_skip_consistency)
    common = ('Hard programs / soft states · Interpreter temperature fixed at 1 · No Gumbel noise\n'
              'Same input and identical program in each comparison · Agreement can be wrong')
    draw(consistency, steps, out / 'interpreter-self-consistency',
         title='Interpreter consistency: identical code, identical input, identical output?',
         ylabel=r'Reference interpreter $D_{\theta_i}$ checkpoint (training updates)',
         footer=f'{len(bank_indices):,} distinct input/program pairs pooled from generators 0–90k\n'
                + common, rows=rows)
    draw(conditional, steps, out / 'generator-conditioned-consistency',
         title='Code-meaning preservation for each generator checkpoint',
         ylabel=r'Generator $G_{\phi_i}$ / reference $D_{\theta_i}$ checkpoint (updates)',
         footer='Each row fixes 512 programs from its generator; reference output uses its paired interpreter\n'
                + common, rows=conditional_rows)
    result = {'status': 'complete', 'source_grid': str(base),
              'source_predictions_sha256': digest(base / 'predictions.npz'),
              'source_evidence_sha256': digest(evidence_file), 'script_sha256': digest(Path(__file__)),
              'metric': 'Exact complete-list agreement for identical input and code, no target comparison',
              'interpreter_temperature': 1.0, 'original_training_run': summary['training_run'],
              'fixed_bank_pairs': len(bank_indices), 'fixed_bank_all_skip_pairs': int((~non_skip).sum()),
              'fixed_bank_non_skip_pairs': int(non_skip.sum()),
              'fixed_bank_cells': rows, 'generator_conditioned_cells': conditional_rows,
              'fixed_bank_symmetric': True, 'all_diagonal_cells_100_percent': True,
              'duplicate_input_program_outputs_verified': True,
              'query_labels_used': False, 'fresh_neural_evaluation': False}
    (out / 'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    manifest = {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out / 'artifact-checksums.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({'fixed_bank_pairs': len(bank_indices), 'all_skip': int((~non_skip).sum()),
                      'fixed_bank_80k_90k': consistency[8,9],
                      'conditional_row80_col90': conditional[8,9],
                      'conditional_row90_col80': conditional[9,8]}))


if __name__ == '__main__':
    main()
