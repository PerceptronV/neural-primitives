"""Exhaustive subsets of the four fitted canonical permutation generators."""
import itertools
import json
import math
import shutil
from pathlib import Path
import sympy
from sympy.combinatorics import Permutation, PermutationGroup
from experiments.nli_paper_control.data import checksum
from language_regularisation.common.provenance import write_json
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'runs/primitive-semantics-group-20261203-v1/summary.json'
base=json.loads(source.read_text());forms=base['fitted_generators'];names=['R1','V','P','E'];rows=[]
for count in range(1,5):
    for subset in itertools.combinations(names,count):
        group=PermutationGroup([Permutation(forms[n]['permutation']) for n in subset]);order=int(group.order())
        rows.append({'generators':subset,'order':order,'equals_S20':order==math.factorial(20),'with_I1_order':100*order,'H_member':bool(group.contains(Permutation(base['targets']['H']))),'T_member':bool(group.contains(Permutation(base['targets']['T'])))})
smallest=min(len(r['generators']) for r in rows if r['equals_S20'])
macros_source=ROOT/'runs/primitive-semantics-20261203-v1/summary.json';increment=json.loads(macros_source.read_text())['macros']['I1']['normal_form']
assert increment['permutation']==list(range(20)) and increment['offset']==1
out=ROOT/'runs/primitive-semantics-basis-20261203-v1';out.mkdir(exist_ok=False)
write_json(out/'summary.json',{'source_sha256':checksum(source),'increment_source_sha256':checksum(macros_source),'script_sha256':checksum(__file__),'sympy_version':sympy.__version__,'rows':rows,'minimum_subset_size_for_S20':smallest,'smallest_subsets':[r['generators'] for r in rows if r['equals_S20'] and len(r['generators'])==smallest],'offset_reason':'Global increment1 modulo100 has order100, commutes with every position permutation, and has trivial intersection with the position-permutation group. Adding it gives the direct product with C100.','scope':'Minimum only among subsets of these four fitted canonical operations, with unrestricted word length. Not minimum neural-token vocabulary, finite-length equivalence, or universal neural execution.'})
shutil.copy(__file__,out/'executed_source.py');print(json.dumps(rows));print('smallest',smallest,[r['generators'] for r in rows if r['equals_S20'] and len(r['generators'])==smallest])
