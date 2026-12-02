"""Training-only frequency-weighted phrase vocabulary/coverage trade-off."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scipy

from experiments.nli_paper_control.fit_phrase_dictionary import checksum
from experiments.nli_paper_control.phrase_dictionary import PhraseDictionary, fit_dictionary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-codes', type=Path, required=True)
    parser.add_argument('--verification-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    prior = json.loads((args.verification_directory / 'summary.json').read_text())
    assert prior['status'] == 'complete'
    assert checksum(args.training_codes) == prior['training_code_source_sha256']
    assert checksum(prior['checkpoint']) == prior['checkpoint_sha256']
    training = np.load(args.training_codes)['calibration_codes']
    assert len(training) == prior['training_episodes']
    # Input snapshots are exactly those verified by the completed exact-dictionary run.
    verified = args.verification_directory
    partition_data = {}
    for name in ('val_id', 'test_id', 'test_ood'):
        data = np.load(verified / f'{name}.verification.npz')
        assert int(data['correct'].sum()) == prior['partitions'][name]['correct']
        partition_data[name] = (data['original_codes'], data['correct'])
    report = {'status': 'running', 'training_codes_sha256': checksum(args.training_codes),
              'checkpoint_sha256': prior['checkpoint_sha256'],
              'training_calibration_seed': prior['training_calibration_seed'],
              'training_episodes': len(training), 'solver': 'SciPy MILP / HiGHS',
              'scipy_version': scipy.__version__,
              'held_out_used_for_fitting': False, 'neural_training': False,
              'fresh_neural_evaluation': False,
              'uncovered_policy': 'Abstention counted wrong; all original denominators retained',
              'source_sha256': {str(p): checksum(p) for p in
                                [Path(__file__), Path(__file__).with_name('phrase_dictionary.py')]},
              'verification_input_sha256': {p.name: checksum(p) for p in
                    sorted(verified.glob('*.verification.npz'))},
              'conditions': {}}
    csv_rows = []
    for budget in range(16, 0, -1):
        codec, fit = fit_dictionary(training, max_symbols=budget, solver_log=True)
        dest = args.output / f'vocab-{budget:02d}'
        dest.mkdir()
        dictionary_file = dest / 'dictionary.json'
        dictionary_file.write_bytes(codec.dumps())
        codec = PhraseDictionary.loads(dictionary_file.read_bytes())
        condition = {'dictionary': codec.phrases, 'fit': fit, 'partitions': {},
                     'dictionary_sha256': checksum(dictionary_file)}
        csv_row = {'budget': budget, 'actual_symbols': len(codec.phrases),
                   'optimal_training_coverage_proved': fit['solver_proved_optimal'],
                   'training_episodes_covered': fit['covered_training_episodes'],
                   'training_episodes_dropped': len(training) - fit['covered_training_episodes'],
                   'distinct_training_programmes_dropped': len(fit['dropped_training_programmes'])}
        for name, (codes, correct) in partition_data.items():
            coverage = np.zeros(len(codes), dtype=bool)
            encoded = np.full(codes.shape, -1, dtype=np.int64)
            lengths = np.zeros(len(codes), dtype=np.int64)
            for i, row in enumerate(codes):
                ids = codec.encode(row)
                if ids is not None:
                    assert np.array_equal(codec.decode(ids), row)
                    coverage[i] = True
                    lengths[i] = len(ids)
                    encoded[i, :len(ids)] = ids
            lost_correct = int(correct[~coverage].sum())
            retained = int(correct[coverage].sum())
            result = {'programmes': len(codes), 'covered': int(coverage.sum()),
                      'coverage': float(coverage.mean()), 'queries': int(correct.size),
                      'original_correct': int(correct.sum()), 'retained_correct': retained,
                      'lost_correct': lost_correct,
                      'accuracy_all_queries': retained / correct.size,
                      'mean_encoded_length_covered': (float(lengths[coverage].mean())
                                                       if coverage.any() else None)}
            artifact = dest / f'{name}.npz'
            np.savez_compressed(artifact, original_codes=codes, encoded_phrase_ids=encoded,
                                encoded_lengths=lengths, covered=coverage,
                                original_correct=correct,
                                retained_correct=correct & coverage[:, None])
            result['artifact_sha256'] = checksum(artifact)
            condition['partitions'][name] = result
            csv_row[f'{name}_coverage'] = result['coverage']
            csv_row[f'{name}_accuracy'] = result['accuracy_all_queries']
            csv_row[f'{name}_lost_correct'] = lost_correct
        assert codec.dumps() == dictionary_file.read_bytes()
        report['conditions'][str(budget)] = condition
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
        csv_rows.append(csv_row)
        print('RESULT ' + json.dumps(csv_row), flush=True)
    with (args.output / 'tradeoff.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    report['status'] = 'complete'
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
