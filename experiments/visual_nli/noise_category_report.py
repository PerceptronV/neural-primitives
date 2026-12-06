"""Frozen empirical category information for the paired noise-amplitude intervention."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.visual_nli.code_statistics import entropy
from experiments.visual_nli.run import read
from language_regularisation.analysis.figures import save_figure, use_headless
from language_regularisation.common.provenance import write_json


def information(codes, categories):
    assert len(codes) == len(categories)
    n = len(codes)
    by_category, by_code = defaultdict(Counter), defaultdict(Counter)
    for code, category in zip(codes, categories):
        code, category = tuple(code), tuple(category)
        by_category[category][code] += 1
        by_code[code][category] += 1
    hc = entropy([sum(v.values()) for v in by_code.values()])
    hy = entropy([sum(v.values()) for v in by_category.values()])
    hc_y = sum(sum(v.values()) / n * entropy(list(v.values())) for v in by_category.values())
    hy_c = sum(sum(v.values()) / n * entropy(list(v.values())) for v in by_code.values())
    assert abs((hc - hc_y) - (hy - hy_c)) < 1e-10
    return {
        'code_entropy_bits': hc,
        'category_entropy_bits': hy,
        'code_given_category_entropy_bits': hc_y,
        'category_given_code_entropy_bits': hy_c,
        'mutual_information_bits': hc - hc_y,
        'empirical_category_oracle_accuracy': sum(max(v.values()) for v in by_code.values()) / n,
    }


def report(control: Path, output: Path):
    records = []
    for label, root in [('unit_noise', control), ('zero_noise', output)]:
        cfg = read(root / 'config.json')
        manifest = read(root / 'confirmation-bank/manifest.json')
        rows = manifest['rows']
        goals, ix = np.unique([r['goal'] for r in rows], return_index=True)
        assert len(goals) == 512
        categories = np.array([manifest['images'][i]['category'] for i in goals])
        assert set(Counter(map(tuple, categories)).values()) == {8}
        for mode in cfg['modes']:
            for seed in cfg['seeds']:
                with np.load(root / 'models' / f'{mode}-seed{seed}' / 'confirmation.npz') as a:
                    codes = a['hard_codes'][ix]
                record = {'mode': mode, 'seed': seed, 'noise': label,
                          'all_slots_equal_fraction': float((codes == codes[:, :1]).all(-1).mean()),
                          'mean_distinct_symbols': float(np.mean([len(set(c)) for c in codes]))}
                for kind, values in [('ordered', codes), ('bag', np.sort(codes, axis=1))]:
                    record.update({kind + '_' + k: v for k, v in information(values, categories).items()})
                records.append(record)
    write_json(output / 'noise-category-information.json', {
        'rows': records,
        'scope': 'Empirical plug-in information over512 equally weighted new-bank goal images (64categories×8views). Evaluator category labels used only for this frozen descriptive analysis. No model fitting, no independent decoding test; finite-sample oracle/MI may be optimistic. Unit/zero-noise hard-forward comparisons retain all3seeds.',
    })
    fig, axes = use_headless().subplots(1, 4, figsize=(13, 3.5))
    fields = [('all_slots_equal_fraction', 'Four identical symbols (%)', 100),
              ('mean_distinct_symbols', 'Distinct symbols / programme', 1),
              ('bag_mutual_information_bits', 'Category–bag information (bits)', 1),
              ('bag_code_given_category_entropy_bits', 'Bag variation within category (bits)', 1)]
    for ax, (field, label, scale) in zip(axes, fields):
        for j, mode in enumerate(['shared', 'pooled']):
            for seed, colour in enumerate(['#0072B2', '#D55E00', '#009E73']):
                yy = [next(r[field] * scale for r in records if r['mode'] == mode and r['seed'] == seed and r['noise'] == noise)
                      for noise in ['unit_noise', 'zero_noise']]
                ax.plot([j - .17, j + .17], yy, 'o-', color=colour, alpha=.85,
                        label=f'Seed {seed}' if j == 0 else None)
        ax.set_xticks([-.17, .17, .83, 1.17], ['Shared\nnoise1', 'Shared\nnoise0', 'Pooled\nnoise1', 'Pooled\nnoise0'], fontsize=8)
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, output / 'noise-category-information',
                title='Paired fixed hard-forward endpoints; empirical category information is descriptive, not held-out decoding', data=records)
    fig.savefig(output / 'noise-category-information.png', dpi=180, bbox_inches='tight')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.control, args.output)
