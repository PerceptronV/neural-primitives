"""All-active-symbol fingerprint table from completed held-out mode probes."""
import json
from pathlib import Path

import numpy as np

from language_regularisation.analysis.figures import save_figure, use_headless

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/primitive-semantics-figures-20261203-v1'
source = ROOT / 'runs/primitive-semantics-modes-20261203-v1/summary.json'
summary = json.loads(source.read_text())
rows = [r for r in summary['rows'] if r['mode'] in ('bare', 'tagged')]


def describe(form):
    p, offset = form['permutation'], form['offset']
    identity = list(range(20))
    if p == identity:
        return 'Identity' if offset == 0 else f'Increment {offset}'
    if offset:
        return f'Other permutation + {offset}'
    if p == identity[::-1]:
        return 'Reverse'
    if p == [i ^ 1 for i in identity]:
        return 'Pair swap'
    if p == identity[::2] + identity[1::2]:
        return 'Even-first'
    if p == identity[:5][::-1] + identity[5:15] + identity[15:][::-1]:
        return 'Reverse both ends'
    for shift in range(1, 20):
        if p == identity[shift:] + identity[:shift]:
            return f'Rotate left {shift}'
    return 'Other permutation'


tokens = sorted({r['token'] for r in rows})
values = np.zeros((len(tokens), 2))
labels = np.empty(values.shape, dtype=object)
data = []
for i, token in enumerate(tokens):
    for j, mode in enumerate(('bare', 'tagged')):
        row = next(r for r in rows if r['token'] == token and r['mode'] == mode)
        acc = row['heldout']['list_accuracy']
        label = describe(row['form'])
        values[i, j] = acc
        labels[i, j] = f'{label}\n{100 * acc:.2f}%'
        data.append({'token': token, 'mode': mode, 'best_fitted_function': label,
                     'calibration_token_accuracy': row['form']['calibration_token_accuracy'],
                     'heldout_list_accuracy': acc,
                     'heldout_token_accuracy': row['heldout']['token_accuracy'],
                     'heldout_lists': row['heldout']['lists'],
                     'offset': row['form']['offset'],
                     'permutation': json.dumps(row['form']['permutation'])})
plt = use_headless()
fig, ax = plt.subplots(figsize=(7, 11))
ax.imshow(values, cmap='YlGnBu', vmin=0, vmax=1, aspect='auto')
for i in range(len(tokens)):
    for j in range(2):
        ax.text(j, i, labels[i, j], ha='center', va='center', fontsize=9,
                color='white' if values[i, j] > .65 else 'black')
ax.set_yticks(range(len(tokens)), [str(t) for t in tokens])
ax.set_xticks([0, 1], ['One-hot input', 'Same argmax input + value-3 flag'])
ax.xaxis.tick_top()
ax.set_ylabel('Hard programme symbol (original 512-symbol IDs)')
ax.grid(False)
fig.text(.5, .02, 'Best permutation-plus-offset fit on 256 calibration lists; agreement on 1,024 fresh lists.\n'
         'All 16 active symbols retained. Low agreement indicates an inadequate fitted description.\n'
         'These output functions do not assert that the resulting soft state is canonical.',
         ha='center', va='bottom', fontsize=8)
save_figure(fig, OUT / 'all-symbol-fingerprints',
            title='A hard symbol can select different functions in different soft-state modes', data=data)
fig.savefig(OUT / 'all-symbol-fingerprints.png', dpi=200, bbox_inches='tight')
plt.close(fig)
