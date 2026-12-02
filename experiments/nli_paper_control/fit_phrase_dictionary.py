"""Fit on saved training codes and assess frozen-dictionary held-out coverage.

Reuses prior verified hard programmes and predictions; no neural execution.
Input Huffman packets only verify provenance of existing codes. The output is
an integer phrase-ID sequence with a fixed lookup dictionary, not bit coding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy

from experiments.nli_paper_control.compression import HuffmanCodec
from experiments.nli_paper_control.phrase_dictionary import PhraseDictionary, fit_dictionary


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-codes', type=Path, required=True)
    parser.add_argument('--verification-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    previous = args.verification_directory
    prior = json.loads((previous / 'summary.json').read_text())
    assert prior['status'] == 'complete'
    assert checksum(args.training_codes) == prior['training_code_source_sha256']
    assert checksum(prior['checkpoint']) == prior['checkpoint_sha256']
    training = np.load(args.training_codes)['calibration_codes']
    assert training.shape == (prior['training_episodes'], prior['slots'])
    codec, fit = fit_dictionary(training, solver_log=True)
    dictionary_file = args.output / 'dictionary.json'
    dictionary_file.write_bytes(codec.dumps())
    codec = PhraseDictionary.loads(dictionary_file.read_bytes())
    report = {'status': 'running', 'checkpoint': prior['checkpoint'],
              'checkpoint_sha256': prior['checkpoint_sha256'],
              'training_calibration_seed': prior['training_calibration_seed'],
              'training_specifications': len(training),
              'training_codes_sha256': checksum(args.training_codes),
              'previous_verification_summary_sha256': checksum(previous / 'summary.json'),
              'scipy_version': scipy.__version__, 'solver': 'SciPy MILP / HiGHS',
              'fit': fit, 'dictionary': codec.phrases,
              'neural_training': False, 'fresh_neural_evaluation': False,
              'evaluation': 'Exact code reconstruction; prior verified predictions reused',
              'source_sha256': {str(p): checksum(p) for p in
                                [Path(__file__), Path(__file__).with_name('phrase_dictionary.py')]},
              'partitions': {}}
    # Verify provenance using the prior frozen whole-program packet and codebook.
    old_codec_file = previous / 'program.codec.json'
    assert checksum(old_codec_file) == prior['codec']['program']['sha256']
    old_codec = HuffmanCodec.loads(old_codec_file.read_bytes())
    assert np.array_equal(old_codec.decode(
        (previous / 'train_calibration.program.nhc').read_bytes()), training)
    partitions = [('train_calibration', training, None)]
    for name in ('val_id', 'test_id', 'test_ood'):
        packet_file = previous / f'{name}.program.nhc'
        assert checksum(packet_file) == prior['partitions'][name]['codecs']['program']['sha256']
        data = np.load(previous / f'{name}.verification.npz')
        codes = data['original_codes']
        assert np.array_equal(old_codec.decode(packet_file.read_bytes()), codes)
        assert np.array_equal(data['decoded_codes'], codes)
        assert int(data['correct'].sum()) == prior['partitions'][name]['correct']
        partitions.append((name, codes, data['correct']))

    for name, codes, correct in partitions:
        coverage = np.zeros(len(codes), dtype=bool)
        encoded = np.full(codes.shape, -1, dtype=np.int64)
        lengths = np.zeros(len(codes), dtype=np.int64)
        decoded = np.full(codes.shape, -1, dtype=np.int64)
        uncovered = []
        examples = []
        for i, row in enumerate(codes):
            result = codec.encode(row)
            if result is None:
                uncovered.append({'episode_index': i, 'programme': row.tolist()})
                continue
            coverage[i] = True
            lengths[i] = len(result)
            encoded[i, :len(result)] = result
            decoded[i] = codec.decode(result)
            assert np.array_equal(row, decoded[i])
            if len(examples) < 5 and row.tolist() not in [e['original'] for e in examples]:
                examples.append({'original': row.tolist(), 'encoded': result,
                                 'decoded': decoded[i].tolist()})
        dest = args.output / f'{name}.encoded.npz'
        np.savez_compressed(dest, original_codes=codes, encoded_phrase_ids=encoded,
                            encoded_lengths=lengths, covered=coverage, decoded_codes=decoded)
        # Check the saved intermediate artifact, not only the in-memory encoding.
        saved = np.load(dest)
        for ids, length, original, covered in zip(saved['encoded_phrase_ids'],
                saved['encoded_lengths'], saved['original_codes'], saved['covered']):
            if covered:
                assert np.array_equal(codec.decode(ids[:length]), original)
        result = {'programmes': len(codes), 'distinct_programmes': len(np.unique(codes, axis=0)),
                  'covered': int(coverage.sum()), 'coverage': float(coverage.mean()),
                  'exact_reconstructions': int(coverage.sum()),
                  'mean_encoded_length_covered': float(lengths[coverage].mean()),
                  'maximum_encoded_length': int(lengths.max()),
                  'uncovered': uncovered, 'examples': examples,
                  'artifact_sha256': checksum(dest)}
        if correct is not None:
            result.update({'queries': int(correct.size), 'original_correct': int(correct.sum()),
                           'retained_correct_uncovered_counted_wrong':
                           int(correct[coverage].sum()),
                           'accuracy_uncovered_counted_wrong':
                           float(correct[coverage].sum() / correct.size),
                           'all_original_predictions_preserved_by_exact_codes':
                           bool(coverage.all())})
        report['partitions'][name] = result
        print(json.dumps({'partition': name, **{k: v for k, v in result.items()
                                               if k not in ('uncovered', 'examples')}}), flush=True)
    assert codec.dumps() == dictionary_file.read_bytes()
    report['dictionary_sha256'] = checksum(dictionary_file)
    report['status'] = 'complete'
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'dictionary': codec.phrases, 'fit': fit}), flush=True)


if __name__ == '__main__':
    main()
