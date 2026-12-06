"""Exact permutation-group calculation for the fitted library's symbolic shadow."""
import json
import math
import shutil
from pathlib import Path

import sympy
from sympy.combinatorics import Permutation, PermutationGroup

from experiments.nli_paper_control.data import checksum
from language_regularisation.common.provenance import write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/primitive-semantics-group-20261203-v1'
OUT.mkdir(exist_ok=False)
source = ROOT / 'runs/primitive-semantics-20261203-v1/summary.json'
macros = json.loads(source.read_text())['macros']
modes_source = ROOT / 'runs/primitive-semantics-modes-20261203-v1/summary.json'
modes = json.loads(modes_source.read_text())['rows']
generators = {name: macros[name]['normal_form'] for name in ['R1', 'V', 'P', 'E']}
generators['HT'] = next(r['form'] for r in modes if r['token'] == 433 and r['mode'] == 'tagged')
assert all(f['offset'] == 0 for f in generators.values())
identity = list(range(20))
targets = {'H': identity[:5][::-1] + identity[5:],
           'T': identity[:15] + identity[15:][::-1]}
rows = []
for names in [('R1', 'V'), ('R1', 'V', 'P'), ('R1', 'V', 'P', 'E'),
              ('R1', 'V', 'P', 'E', 'HT')]:
    group = PermutationGroup([Permutation(generators[n]['permutation']) for n in names])
    order = int(group.order())
    membership = {name: bool(group.contains(Permutation(p))) for name, p in targets.items()}
    rows.append({'generators': list(names), 'order': order, 'equals_S20': order == math.factorial(20),
                 'target_membership': membership, 'stabiliser_base': group.base,
                 'strong_generators': [g.array_form for g in group.strong_gens]})
write_json(OUT / 'summary.json', {
    'source': str(source), 'source_sha256': checksum(source),
    'mode_source': str(modes_source), 'mode_source_sha256': checksum(modes_source),
    'script_sha256': checksum(__file__), 'sympy_version': sympy.__version__,
    'fitted_generators': generators, 'training_codes': {n: macros[n]['code'] for n in ['R1','V','P','E']},
    'targets': targets, 'groups': rows,
    'scope': 'Exact algebra of fitted canonical permutations only. This does not prove arbitrarily long neural compositions realise this group, does not give a short code for H/T, and does not repair input-distribution failures.',
    'word_expansion': 'A separate SymPy generator_product(original=True) attempt was deliberately interrupted after roughly15 seconds without a word. No word-length or shortest-code claim is made.',
})
shutil.copy(__file__, OUT / 'executed_source.py')
print(json.dumps([{k: r[k] for k in ['generators','order','equals_S20','target_membership']} for r in rows]))
