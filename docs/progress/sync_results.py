"""Copy completed, audited scientific assets into the portable presentation."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sources={
'runs/primitive-semantics-seed1-fractional-20261203-v1':['fractional-protocol'],
'runs/primitive-semantics-boundary-discovery-20261203-v1':['boundary-discovery'],
'runs/meta-structure-information-20261203-v1':['information-loss-decomposition'],
'runs/visual-nli-analysis-20261203-v2':['all-twelve-accuracy','all-twelve-edits','all-twelve-directional','fixed-execution-trace'],
'runs/visual-nli-extras-20261203-v2':['hard-forward-followup','code-diversity','native-error-decomposition','predicate-marginals'],
'runs/visual-nli-noisy-validation-20261203-v1':['noise-task-counterfactual','noise-repeated-map','slot-distribution-similarity'],
'runs/primitive-semantics-trace53-20261203-v1':['tail-data'],
'runs/primitive-semantics-temperature-20261203-v1':['prefix-temperature'],
'runs/primitive-semantics-search-audit-20261203-v2':['inference-comparison'],
'runs/visual-nli-noise-bound-20261203-v1':['normalised-gumbel-bound'],
'runs/nli-sampling-reliability-20261203-v1':['sampling-reliability'],
'runs/primitive-semantics-figures-20261203-v1':['composition','causal-flag','flag-dose','input-shift','two-mode-fidelity','boundary-repair','boundary-all47','comparison-with-family-control','all-symbol-fingerprints'],
'runs/meta-structure-frozen-20261203-v1':['edit-transfer','information-structure','code-overlap','local-map-decomposition'],
}
manifest={}
for base,stems in sources.items():
 for stem in stems:
  for ext in ['pdf','titled.pdf','csv','png']:
   p=ROOT/base/f'{stem}.{ext}';assert p.exists(),p
   dest=HERE/'assets/figures'/f'new-{stem}.{ext}';shutil.copyfile(p,dest)
   manifest[str(p.relative_to(ROOT))]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'copied_to':str(dest.relative_to(HERE))}
(HERE/'new-evidence-sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(f'Copied {len(manifest)} audited scientific figure assets')
