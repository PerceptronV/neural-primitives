"""Publish the phrase recurrence report only after all three seeds per schedule exist."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np

from language_regularisation.common.provenance import write_json
from nli_phrase_recurrence import BANKS, MIN_MATCHES, N, SCHEDULES, read


def report(out):
    final = out/'final'
    findings = read(final/'results.json')
    population = [f'{name}_s{seed}' for name in SCHEDULES for seed in range(3)]
    assert set(findings['models']) == set(population) and len(population) == 12
    arrays = {}; indices = {}
    for cell in population:
        meta = read(out/'probes'/cell/'summary.json')
        assert meta['step'] == 60000 and meta['fit_gap'] == 0 and meta['stats']['exact_reconstructions'] == 10000
        assert len(meta['phrases']) == len(findings['models'][cell])
        with np.load(out/'probes'/cell/'outputs.npz') as fp:
            arrays[cell] = fp['outputs']
        indices[cell] = {str(tuple(p)):i for i,p in enumerate(meta['phrases'])}
        assert arrays[cell].shape == (len(indices[cell]),3,N,20)
    comparisons = 0
    with (final/'all-agreement-counts.csv').open() as f:
        for row in csv.DictReader(f):
            a,b=row['a'],row['b']
            differences = arrays[a][indices[a][row['phrase_a']]] != arrays[b][indices[b][row['phrase_b']]]
            expected = N-np.any(differences,axis=-1).sum(axis=-1)
            assert expected.tolist() == [int(row[k]) for k in BANKS]
            comparisons += 1
    with (final/'coverage.csv').open() as f:
        rows=list(csv.DictReader(f))
    lines=['Behavioural recurrence of compression-selected phrases',
           '12 independently fitted model libraries: three paired training seeds per schedule, fixed update 60,000.',
           f'Strong match: at least {MIN_MATCHES}/{N} entire outputs identical on each of two uniform banks.',
           'The binary-input check uses a third bank of 1,024 lists of values 0 and 99.', '',
           'Complete-set matches by schedule (all three seeds) and across the balanced grid (all twelve cells)']
    for group in [*SCHEDULES,'all']:
        r=findings['groups'][group]
        lines.append(f"{group}: {len(r['uniform'])}/{r['anchor_macros']} anchor macros have a pairwise-confirmed macro in every library. {len(r['including_binary'])} also meet the binary threshold throughout.")
        for match in r['uniform']:
            lines.append('  '+' | '.join(f"{cell} {entry['phrase']} ({entry['label']})" for cell,entry in match.items()))
    lines.extend(['','Directional phrase coverage. Select the highest-scoring counterpart on the first uniform bank. Numerators and denominators below count source-phrase comparisons, not independent training runs.'])
    for title,accept in [
        ('Same schedule, different seed', lambda a,b:a[:-3]==b[:-3]),
        ('Different schedule, same seed', lambda a,b:a[-2:]==b[-2:]),
        ('Different schedule and seed', lambda a,b:a[:-3]!=b[:-3] and a[-2:]!=b[-2:])]:
        for search in ['macro','any']:
            selected=[r for r in rows if r['search']==search and accept(r['a'],r['b'])]
            nums=[sum(int(r[k]) for r in selected) for k in ['matched','phrases','binary_robust']]
            lines.append(f'{title}, target {search}: {nums[0]}/{nums[1]} uniform-confirmed; {nums[2]}/{nums[1]} also pass on binary inputs.')
    lines.extend(['','Macro targets are compression-selected multi-symbol entries. Any targets also admit literal symbols. Operation labels are descriptive. Agreement concerns standalone decoded outputs on these finite input banks. The same three seed identities recur across schedules.'])
    (final/'report.txt').write_text('\n'.join(lines)+'\n')
    write_json(final/'verification.json',dict(cells=12,seeds_per_schedule=3,lists_per_bank=N,
                                             entry_pairs_recounted=comparisons,passed=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    try:
        while not (args.output/'final/phrase-coverage.titled.pdf').exists():
            for path in ['training-failure.json','analysis-failure.json']:
                if (args.output/path).exists():
                    raise RuntimeError(f'Upstream failure: {path}')
            time.sleep(30)
        report(args.output)
    except BaseException as error:
        write_json(args.output/'report-failure.json',dict(error=repr(error)))
        raise
