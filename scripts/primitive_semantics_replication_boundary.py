"""Prospective independent-seed replication of the discovered HT boundary repair."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from primitive_semantics_replication import FullExecutor
from primitive_semantics_nli import apply_form, score
from experiments.nli_paper_control.data import checksum
from language_regularisation.common.provenance import write_json, module_hash



def ht_candidates(protocols):
    """Choose by calibration and token IDs; held-out condition fields are ignored."""
    identity = list(range(20))
    target = identity[:5][::-1] + identity[5:15] + identity[15:][::-1]
    return sorted((r['prefix'], r['suffix']) for r in protocols
                  if r['identity_protocol_candidate']
                  and r['fit']['offset'] == 0 and r['fit']['permutation'] == target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replication', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    request = json.loads((args.replication / 'request.json').read_text())
    summary = json.loads((args.replication / 'summary.json').read_text())
    identity = list(range(20))
    target_permutation = identity[:5][::-1] + identity[5:15] + identity[15:][::-1]
    # Selection accesses only fixed calibration criteria and the fitted permutation.
    candidates = ht_candidates(summary['protocols'])
    metadata = {'seed': 2026120320, 'checkpoint': request['checkpoint'],
                'checkpoint_sha256': request['checkpoint_sha256'],
                'calibration_candidates': candidates,
                'selected_code': candidates[0] if candidates else None,
                'selection': 'Lexicographically first calibration-qualified identity-protocol pair whose fitted function reverses both first5 and last5 positions. No held-out outcome enters selection.',
                'replication_summary_sha256': checksum(args.replication / 'summary.json'),
                'source_sha256': checksum(__file__), 'executor_source_sha256': checksum(Path(__file__).with_name('primitive_semantics_replication.py')),
                'conditions': 'Soft; one projection at macro boundary; one projection inside the first HT macro after its prefix. HT,HT projects only the first HT prefix in the internal condition.'}
    write_json(args.output / 'request.json', metadata)
    shutil.copy(__file__, args.output / 'executed_source.py')
    shutil.copy(Path(__file__).with_name('primitive_semantics_replication.py'), args.output / 'executor_source.py')
    if not candidates:
        write_json(args.output / 'summary.json', {'status': 'no_matching_macro', **metadata})
        print('No calibration-qualified HT macro; no substitute selected.')
        return
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    ex = FullExecutor(Path(request['checkpoint']), args.device)
    rng = np.random.default_rng(metadata['seed'])
    sets = {'iid': rng.integers(0, 100, (1024, 20)),
            'binary': rng.choice([0, 99], size=(256, 20)),
            'constants': np.repeat(np.arange(100)[:, None], 20, axis=1)}
    macros = request['task_macros_for_annotation_only']
    macros['HT'] = {'code': list(candidates[0]), 'permutation': target_permutation, 'offset': 0}
    eligible = set(summary['composition']['eligible']) | {'HT'}
    pairs = [('HT', name) for name in macros] + [(name, 'HT') for name in macros if name != 'HT']
    assert len(pairs) == 47
    ex.verify(sets['iid'][:8], list(candidates[0]))
    rows, arrays = [], {}
    for distribution, x in sets.items():
        arrays[f'input_{distribution}'] = x
        for a, b in pairs:
            target = apply_form(apply_form(x, macros[a]), macros[b])
            outputs = {c: [] for c in ('soft', 'boundary_hard', 'internal_HT_hard')}
            for start in range(0, len(x), 128):
                base = ex.state(x[start:start + 128])
                first = ex.macro(base, macros[a]['code'])
                outputs['soft'].append(ex.macro(first, macros[b]['code']).argmax(-1).cpu().numpy() - 1)
                outputs['boundary_hard'].append(ex.macro(ex.harden(first), macros[b]['code']).argmax(-1).cpu().numpy() - 1)
                state = base
                for which, name in enumerate((a, b)):
                    for position, token in enumerate(macros[name]['code']):
                        state = ex.step(state, token)
                        if name == 'HT' and position == 0 and (a != 'HT' or which == 0):
                            state = ex.harden(state)
                outputs['internal_HT_hard'].append(state.argmax(-1).cpu().numpy() - 1)
            for condition, pieces in outputs.items():
                prediction = np.concatenate(pieces)
                arrays[f'{distribution}_{a}_{b}_{condition}'] = prediction
                rows.append({'distribution': distribution, 'first': a, 'second': b,
                             'condition': condition, 'eligible': a in eligible and b in eligible,
                             **score(prediction, target)})
    np.savez_compressed(args.output / 'arrays.npz', **arrays)
    write_json(args.output / 'summary.json', {'status': 'complete', **metadata, 'macros': macros,
                                            'eligible_macros': sorted(eligible), 'rows': rows,
                                            'weights_unchanged': module_hash(ex.d) == ex.hash and module_hash(ex.g) == ex.ghash})
    print(json.dumps({'selected_code': candidates[0], 'rows': len(rows), 'status': 'complete'}))


if __name__ == '__main__':
    main()
