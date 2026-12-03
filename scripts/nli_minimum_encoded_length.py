"""Fit flat, lossless phrasebooks to the frequency-weighted seed-0 code corpus."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from experiments.nli_paper_control.phrase_dictionary import PhraseDictionary


def segments(code):
    if not code:
        yield ()
    for end in range(1, len(code) + 1):
        for rest in segments(code[end:]):
            yield (code[:end], *rest)


def fit(counts, budget):
    literals = sorted({(v,) for code in counts for v in code})
    # One choice per distinct program. Every possible segmentation is represented.
    choices = [(code, parts) for code in sorted(counts) for parts in segments(code)]
    macros = sorted({p for _, parts in choices for p in parts if len(p) > 1})
    macro_index = {p: i for i, p in enumerate(macros)}
    offset = len(macros)
    code_index = {code: i for i, code in enumerate(sorted(counts))}
    dependencies = [(offset + j, macro_index[p]) for j, (_, parts) in enumerate(choices)
                    for p in set(parts) if len(p) > 1]
    n = offset + len(choices)
    nrows = len(counts) + 1 + len(dependencies)
    matrix = lil_matrix((nrows, n))
    lower = np.full(nrows, -np.inf)
    upper = np.zeros(nrows)
    lower[:len(counts)] = upper[:len(counts)] = 1
    matrix[len(counts), :offset] = 1
    upper[len(counts)] = budget
    # One saved corpus token outweighs any change in the dictionary-length tie-break.
    scale = 1 + sum(map(len, macros))
    objective = np.zeros(n)
    objective[:offset] = [len(p) for p in macros]
    for j, (code, parts) in enumerate(choices, offset):
        matrix[code_index[code], j] = 1
        objective[j] = counts[code] * len(parts) * scale
    for row, (choice, macro) in enumerate(dependencies, len(counts) + 1):
        matrix[row, choice] = 1
        matrix[row, macro] = -1
    result = milp(objective, integrality=np.ones(n), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix.tocsc(), lower, upper),
                  options={'mip_rel_gap': 0.0})
    if not result.success or result.mip_gap != 0:
        raise RuntimeError(result.message)
    chosen = [p for p, i in macro_index.items() if result.x[i] > 0.5]
    tokens = (round(result.fun) - sum(map(len, chosen))) // scale
    return PhraseDictionary(literals + chosen), tokens, result.mip_gap


def evaluate(codec, codes):
    usage = Counter()
    histogram = Counter()
    for code, frequency in Counter(codes).items():
        parse = codec.encode(code)
        assert parse is not None and codec.decode(parse) == code
        histogram[len(parse)] += frequency
        for i in parse:
            usage[i] += frequency
    total = sum(length * frequency for length, frequency in histogram.items())
    return {'programs': len(codes), 'exact_reconstructions': sum(histogram.values()),
            'encoded_entries': total, 'mean_entries': total / len(codes),
            'length_counts': dict(histogram), 'phrase_uses': dict(usage)}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((args.corpus / 'summary.json').read_text())
    report = {'checkpoint': metadata['checkpoint'], 'checkpoint_sha256': metadata['checkpoint_sha256'],
              'calibration_seed': metadata['training_calibration_seed'], 'model_seed': 0,
              'scipy': scipy.__version__, 'source_sha256': checksum(Path(__file__)),
              'corpus_sha256': {}, 'conditions': {}}
    corpus = {}
    for split, details in metadata['partitions'].items():
        path = args.corpus / f'{split}.encoded.npz'
        report['corpus_sha256'][split] = checksum(path)
        assert report['corpus_sha256'][split] == details['artifact_sha256']
        with np.load(path) as data:
            corpus[split] = [tuple(row) for row in data['original_codes'].tolist()]
    for variant in ('four_slots', 'skips_removed'):
        banks = corpus if variant == 'four_slots' else {
            split: [tuple(v for v in row if v) for row in codes] for split, codes in corpus.items()}
        counts = Counter(banks['train_calibration'])
        budgets = [0, 1, 4, 8, 16, len([p for p in counts if len(p) > 1])]
        cells = report['conditions'][variant] = {}
        for budget in sorted(set(budgets)):
            codec, optimum, gap = fit(counts, budget)
            metrics = {split: evaluate(codec, codes) for split, codes in banks.items()}
            assert metrics['train_calibration']['encoded_entries'] == optimum
            cells[budget] = {'phrases': codec.phrases, 'mip_gap': gap, 'partitions': metrics}
            (args.output / f'{variant}-{budget}.dictionary.json').write_bytes(codec.dumps())
            print(variant, budget, [round(m['mean_entries'], 4) for m in metrics.values()], flush=True)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
