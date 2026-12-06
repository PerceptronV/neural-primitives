"""Compare every pair of used compression entries across different NLI seeds."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.nli_paper_control.data import checksum
from experiments.nli_paper_control.phrase_dictionary import PhraseDictionary
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json
from nli_minimum_encoded_length import evaluate
from nli_phrase_recurrence import (
    BANKS, CALIBRATION, MIN_MATCHES, N, SCHEDULES, annotate, group_matches,
    input_banks, read, save_csv, whole_list_scores,
)


def load_used(path, banks, calibration):
    info = read(path / 'summary.json')
    codec = PhraseDictionary.loads((path / 'dictionary.json').read_bytes())
    assert info['step'] == 60000 and info['fit_gap'] == 0
    assert list(map(list, codec.phrases)) == info['phrases']
    assert checksum(path / 'training-codes.npz') == info['code_archive_sha256']
    with np.load(path / 'training-codes.npz') as archive:
        assert np.array_equal(archive['indices'], calibration)
        assert archive['codes'].shape == (10000, 4)
        corpus = [tuple(int(v) for v in code if v) for code in archive['codes']]
    counts = evaluate(codec, corpus)
    assert counts['exact_reconstructions'] == 10000
    assert counts['encoded_entries'] == info['stats']['encoded_entries']
    assert counts['phrase_uses'] == {int(i): n for i, n in info['stats']['phrase_uses'].items()}
    assert checksum(path / 'outputs.npz') == info['probe_archive_sha256']
    with np.load(path / 'outputs.npz') as archive:
        pred = archive['outputs']
    assert pred.shape == (len(codec.phrases), len(BANKS), N, 20)
    used = sorted(counts['phrase_uses'])
    entries = [dict(cell=path.name, schedule=info['schedule'], seed=info['seed'],
                    entry_id=i, symbols=list(codec.phrases[i]), uses=counts['phrase_uses'][i],
                    length=len(codec.phrases[i]), action=annotate(pred[i], banks)) for i in used]
    return entries, pred[used]


def draw_seed_pair(dest, pair, entries, scores, rows):
    # Within each schedule, align descriptive action names to help locate matches.
    axes = []
    for seed in pair:
        blocks = []
        for schedule in SCHEDULES:
            cell = f'{schedule}_s{seed}'
            if cell in entries:
                ordered = sorted(enumerate(entries[cell]), key=lambda item: (item[1]['action'], item[1]['symbols']))
                blocks.extend((cell, i, e) for i, e in ordered)
        axes.append(blocks)
    if not all(axes):
        return
    left, right = axes
    similarity = [[scores[a, b][i, j, 1] / N for b, j, _ in right] for a, i, _ in left]
    plt = use_headless()
    fig, ax = plt.subplots(figsize=(max(8, len(right)*.18+2), max(7, len(left)*.18+2)))
    image = ax.imshow(similarity, vmin=0, vmax=1, cmap='Blues', interpolation='nearest', aspect='auto')
    for axis, items in zip(('y', 'x'), axes, strict=True):
        labels = [str(entry['symbols']) for _, _, entry in items]
        ticks = np.arange(len(items))
        if axis == 'x':
            ax.set_xticks(ticks, labels, rotation=90, fontsize=7)
        else:
            ax.set_yticks(ticks, labels, fontsize=7)
        for cell, count in Counter(c for c, _, _ in items).items():
            begin = next(k for k, (c, _, _) in enumerate(items) if c == cell)
            mid = begin + (count-1)/2
            _, g, d = SCHEDULES[cell.rsplit('_s', 1)[0]]
            label = f'G {g} / D {d}'
            if axis == 'x':
                ax.axvline(begin-.5, color='0.5', linewidth=.6)
                ax.text(mid, 1.008, label, transform=ax.get_xaxis_transform(), ha='center', va='bottom')
            else:
                ax.axhline(begin-.5, color='0.5', linewidth=.6)
                ax.text(1.008, mid, label, transform=ax.get_yaxis_transform(), rotation=-90, ha='left', va='center')
    ax.set_ylabel(f'Seed {pair[0]} primitive')
    ax.set_xlabel(f'Seed {pair[1]} primitive')
    ax.grid(False)
    fig.colorbar(image, ax=ax, pad=.08, shrink=.5, label='Exact output agreement on 1,024 fresh uniform lists')
    save_figure(fig, dest / f'seeds-{pair[0]}-{pair[1]}.pdf',
                title=f'Primitive similarities across seeds {pair[0]} and {pair[1]}', data=rows, close=True)


def compare(run, partial=False):
    cells = [f'{s}_s{k}' for s in SCHEDULES for k in range(3)]
    if partial:
        cells = [c for c in cells if (run/'probes'/c/'summary.json').is_file()]
    dest = run/('all-primitives' if len(cells) == 12 else f'all-primitives-interim-{len(cells):02d}')
    dest.mkdir(exist_ok=True)
    banks = input_banks(run)
    with np.load(CALIBRATION) as archive:
        calibration = archive['calibration_indices']
    assert len(np.unique(calibration)) == len(calibration) == 10000
    entries, predictions = {}, {}
    for cell in cells:
        entries[cell], predictions[cell] = load_used(run/'probes'/cell, banks, calibration)
    inventory = [e for cell in cells for e in entries[cell]]
    save_csv(dest/'inventory.csv', list(inventory[0]), inventory)
    scores = {}
    for a, b in combinations(cells, 2):
        v = whole_list_scores(predictions[a], predictions[b])
        scores[a, b] = v
        scores[b, a] = v.transpose(1, 0, 2)
    rows = []
    model_pairs = []
    for pair in combinations(range(3), 2):
        pair_rows = []
        for a in (c for c in cells if c.endswith(f'_s{pair[0]}')):
            for b in (c for c in cells if c.endswith(f'_s{pair[1]}')):
                v = scores[a, b]
                strong = v[:, :, :2].min(axis=2) >= MIN_MATCHES
                model_pairs.append(dict(a=a, b=b, pairs=strong.size, strong=int(strong.sum()),
                                        including_binary=int((strong & (v[:, :, 2] >= MIN_MATCHES)).sum())))
                for i, first in enumerate(entries[a]):
                    for j, second in enumerate(entries[b]):
                        row = dict(a=a, symbols_a=first['symbols'], uses_a=first['uses'], action_a=first['action'],
                                   b=b, symbols_b=second['symbols'], uses_b=second['uses'], action_b=second['action'],
                                   lists_per_bank=N)
                        for k, bank in enumerate(BANKS):
                            row[bank+'_matches'] = int(v[i, j, k])
                            row[bank+'_similarity'] = int(v[i, j, k])/N
                        pair_rows.append(row)
        if pair_rows:
            draw_seed_pair(dest, pair, entries, scores, pair_rows)
            rows.extend(pair_rows)
    assert len(rows) == sum(r['pairs'] for r in model_pairs)
    save_csv(dest/'cross-seed-pairs.csv', list(rows[0]), rows)
    save_csv(dest/'model-pairs.csv', list(model_pairs[0]), model_pairs)
    eligible = {cell: range(len(es)) for cell, es in entries.items()}
    groups = {}
    for name, members in [('all', cells), *((s, [c for c in cells if c.startswith(s+'_')]) for s in SCHEDULES)]:
        if len(members) != (12 if name == 'all' else 3):
            continue
        groups[name] = {}
        for binary, label in ((False, 'uniform'), (True, 'including_binary')):
            groups[name][label] = [
                {c: entries[c][i] for c, i in witness.items()}
                for witness in group_matches(members, scores, eligible, binary=binary)]
    write_json(dest/'summary.json', dict(
        cells=cells, checkpoint_update=60000, pairs=len(rows), model_pairs=len(model_pairs),
        inventory='Entries with positive usage in the optimal skip-stripped training parse',
        training_specifications=len(calibration), split='train_fit', extra_phrase_budget=8,
        calibration_archive=str(CALIBRATION), calibration_sha256=checksum(CALIBRATION),
        probe_inputs_sha256=checksum(run/'probe-inputs.npz'), lists_per_bank=N,
        banks={'selection': 'uniform integers 0 to 99', 'confirmation': 'fresh uniform integers 0 to 99',
               'binary': 'values 0 and 99'},
        similarity='Fraction of common inputs with all 20 argmax outputs equal',
        threshold=MIN_MATCHES, groups=groups))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--partial', action='store_true', help='Score all currently available cells.')
    args = parser.parse_args()
    compare(args.run, args.partial)
