"""Interpret the actual lossless singleton phrasebook; frozen model, fresh probes."""
import json,shutil
from pathlib import Path
import numpy as np,torch
from primitive_semantics_nli import ROOT,apply_form,score
from primitive_semantics_replication import FullExecutor
from experiments.nli_paper_control.data import checksum
from language_regularisation.common.provenance import write_json,module_hash
out=ROOT/'runs/primitive-semantics-phrasebook-20261203-v1';out.mkdir(exist_ok=False)
dpath=ROOT/'runs/nli-minimum-phrase-vocabulary-20261202-v1/dictionary.json';phrases=json.loads(dpath.read_text())['phrases'];oldpath=ROOT/'runs/primitive-semantics-20261203-v1/summary.json';old=json.loads(oldpath.read_text())
ckpt=ROOT/'runs/nli-4x512-gen01-int05-20261117-v1/training/best-id-diagnostic.pt';seed=2026120374;rng=np.random.default_rng(seed);sets={'iid':rng.integers(100,size=(1024,20)),'binary':rng.choice([0,99],size=(256,20))}
conditions={'D3_alone':[0,0,0,56],'D5_alone':[0,0,0,84],'D13_alone':[0,0,0,433],'D13_D3':[433,0,0,56],'D13_D5':[433,0,0,84],'D13_D3_middle':[0,433,56,0],'D13_D3_late':[0,0,433,56],'D3_D13_reversed':[56,0,0,433]}
write_json(out/'request.json',dict(seed=seed,checkpoint_sha256=checksum(ckpt),dictionary_sha256=checksum(dpath),prior_forms_sha256=checksum(oldpath),source_sha256=checksum(__file__),conditions=conditions,fit='Use previously fitted forms, no fitting on fresh inputs',notes='Exact full-coverage minimum-cardinality dictionary, not safe-boundary dictionary. Entry IDs are zero-based JSON order. Retain literal skips.'))
torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False;ex=FullExecutor(ckpt,'cuda:0');arrays={**sets};mapping=[]
for i,phrase in enumerate(phrases):
 assert len(phrase)==1
 token=phrase[0];form=old['symbols'][str(token)]['normal_form'];row=dict(dictionary_id=i,expansion=phrase,normal_form_on_one_hot_inputs=form,scores={})
 for name,x in sets.items():
  pred=ex.execute(x,phrase);arrays[f'D{i}_{name}']=pred;row['scores'][name]=score(pred,apply_form(x,form))
 mapping.append(row)
rows={};audits=[]
for name,code in conditions.items():
 audits.append(ex.verify(sets['iid'][:8],code));rows[name]={}
 for mode in ['soft_state','hard_each']:
  pred=ex.execute(sets['iid'],code,hard_each=mode=='hard_each');arrays[f'{name}_{mode}']=pred
  x=sets['iid'];targets={'identity':x,'increment5':(x+5)%100,'increment2':(x+2)%100,'rotate2':np.roll(x,-2,axis=1),'adjacent_swap':x[:,np.arange(20)^1]};rows[name][mode]={k:score(pred,v) for k,v in targets.items()}
assert np.array_equal(arrays['D13_D3_soft_state'],arrays['D13_D3_middle_soft_state'])
assert np.array_equal(arrays['D13_D3_soft_state'],arrays['D13_D3_late_soft_state'])
np.savez_compressed(out/'predictions.npz',**arrays);write_json(out/'phrasebook-mapping.json',mapping);write_json(out/'summary.json',dict(conditions=rows,official_forward_audits=audits,skip_relocation_exact=True,weights_unchanged=module_hash(ex.d)==ex.hash and module_hash(ex.g)==ex.ghash));shutil.copy(__file__,out/'executed_source.py')
print(json.dumps({'mapping':mapping,'conditions':rows}))
