"""Readable figure-only rendering of the retained 53-trace causal audit."""
import json
from pathlib import Path
import numpy as np
from language_regularisation.analysis.figures import save_figure, use_headless

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/primitive-semantics-trace53-20261203-v1'
rows = json.loads((OUT / 'summary.json').read_text())['rows']
plt = use_headless()
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
conditions = ['native', 'argmax_state', 'tail_shape_donor', 'uniform_tail_same_mass',
              'zero_skip_fixed_control', 'synthetic_skip_data', 'hard_program']
labels = ['Original state', 'Argmax state', 'Donor probability tail',
          'Uniform tail (same mass)', 'Skip gate zero (control fixed)',
          'Synthetic skip-data state', 'Argmax programme']
for ax, distribution, title in zip(axes, ['iid', 'exclude53'],
                                    ['Uniform IID inputs', 'Inputs excluding 53']):
    for j, key in enumerate(['recipient_accuracy', 'donor_accuracy']):
        values = [next(r[key] for r in rows if r['distribution'] == distribution
                       and r['condition'] == c) * 100 for c in conditions]
        positions = np.arange(len(values)) + (j - .5) * .34
        ax.barh(positions, values, .34, label=key.replace('_accuracy', ' output'))
        for y, value in zip(positions, values):
            ax.text(value + 1, y, f'{value:.1f}', va='center', fontsize=8)
    ax.set_title(title)
    ax.set_yticks(range(len(conditions)), labels, fontsize=10)
    ax.set_xlim(0, 110)
    ax.set_xlabel('Exact rotated-list agreement (%)')
    ax.grid(axis='y', visible=False)
axes[0].invert_yaxis()
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.5, -.06),
           ncol=2, frameon=False)
save_figure(fig, OUT / 'tail-data',
            title='The original 53 trace stores query data in a skip-gated probability tail', data=rows)
fig.savefig(OUT / 'tail-data.png', bbox_inches='tight', dpi=200)
plt.close(fig)
