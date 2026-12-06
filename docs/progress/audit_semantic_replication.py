"""Independent NumPy rescoring of the second NLI seed's causal and composition probes."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
base=ROOT/'runs/primitive-semantics-seed1-semantics-20261203-v2'
s=json.loads((base/'summary.json').read_text());req=json.loads((base/'request.json').read_text())
assert s['status']=='complete' and s['weights_unchanged']
x=np.load(base/'inputs.npz');pred=np.load(base/'predictions.npz');checks=0;counterexamples=[]
for r in s['protocols']:
 if not r['heldout_evaluated']:continue
 target=(x['iid'][:,r['fit']['permutation']]+r['fit']['offset'])%100
 for condition,scores in r['conditions'].items():
  y=pred[f"pair_{r['prefix']}_{r['suffix']}_{condition}"]
  assert abs((y==target).all(-1).mean()-scores['fitted_function']['list_accuracy'])<1e-12
  assert abs((y==target).mean()-scores['fitted_function']['token_accuracy'])<1e-12
  checks+=1
 native=pred[f"pair_{r['prefix']}_{r['suffix']}_native"]
 hard=pred[f"pair_{r['prefix']}_{r['suffix']}_hard"]
 different=int(np.any(native!=hard,axis=-1).sum())
 if different:counterexamples.append({'prefix':r['prefix'],'suffix':r['suffix'],'disagreeing_lists':different,'lists':len(native)})
for token,r in s['symbols'].items():
 for split in ['iid','binary','constants']:
  form=r['form']
  target=(x[split][:,form['permutation']]+form['offset'])%100
  y=pred[f'symbol_{token}_{split}']
  score=r['scores'][split]
  if 'normal_form' in score:score=score['normal_form']
  assert abs((y==target).all(-1).mean()-score['list_accuracy'])<1e-12
  assert abs((y==target).mean()-score['token_accuracy'])<1e-12;checks+=1

functions=json.loads((ROOT/'runs/nli-paper-control-20261103-v1/dataset/functions.evaluator.json').read_text())
forms={r['witness'][0]:json.loads(r['canonical_source']) for r in functions if len(r['witness'])==1}
assert len(forms)==23

def apply(a,name):
 permutation,offset=forms[name];return (a[:,permutation]+offset)%100
composition=[];inputs=pred['composition_input']
for r in s['composition']['rows']:
 target=apply(apply(inputs,r['first']),r['second'])
 for condition in ['soft','boundary_hard','every_token_hard']:
  y=pred[f"composition_{r['first']}_{r['second']}_{condition}"];hit=(y==target).all(-1)
  assert abs(hit.mean()-r[condition]['list_accuracy'])<1e-12
  assert abs((y==target).mean()-r[condition]['token_accuracy'])<1e-12
  composition.append({'first':r['first'],'second':r['second'],'condition':condition,'eligible':r['eligible'],'correct':int(hit.sum()),'lists':len(hit)});checks+=1
assert len(composition)==529*3
for name,r in s['task_macros'].items():
 for split in ['iid','binary','constants']:
  target=apply(x[split],name)
  for mode in ['soft','hard_each']:
   key=f'macro_{name}_{split}_{mode}'
   if key not in pred:continue
   hit=pred[key]==target;score=r['scores'][f'{split}_{mode}']
   assert abs(hit.all(-1).mean()-score['list_accuracy'])<1e-12;checks+=1
checkpoint=ROOT/req['checkpoint'];assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==req['checkpoint_sha256']
result={'passed':True,'saved_score_comparisons':checks,'qualified_identity_protocols':sum(r['identity_protocol_candidate'] for r in s['protocols']),'nonclosure_pairs':len(counterexamples),'disagreeing_pair_lists':sum(r['disagreeing_lists'] for r in counterexamples),'tested_pair_lists':len(s['protocols'])*len(x['iid']),'counterexamples':counterexamples,'composition':composition,'sources_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [base/'summary.json',base/'request.json',base/'inputs.npz',base/'predictions.npz',checkpoint]},'scope':'Saved-prediction rescoring and checkpoint provenance; no model update or independent forward replay.'}
# The previously retained positive-control run uses the identical128 composition inputs.
oldbase=ROOT/'runs/primitive-semantics-replication-methodcheck-20261203-v2'
olds=json.loads((oldbase/'summary.json').read_text());oldp=np.load(oldbase/'predictions.npz')
np.testing.assert_array_equal(oldp['composition_input'],inputs)
oldrows=[]
for r in olds['composition']['rows']:
 target=apply(apply(inputs,r['first']),r['second'])
 for condition in ['soft','boundary_hard','every_token_hard']:
  y=oldp[f"composition_{r['first']}_{r['second']}_{condition}"];hit=(y==target).all(-1)
  assert abs(hit.mean()-r[condition]['list_accuracy'])<1e-12
  oldrows.append({'first':r['first'],'second':r['second'],'condition':condition,'eligible':r['eligible'],'correct':int(hit.sum()),'lists':len(hit)})
result['matched_original_composition']=oldrows
result['matched_composition_inputs_identical']=True
result['additional_original_composition_checks']=len(oldrows)
for pp in [oldbase/'summary.json',oldbase/'predictions.npz',oldbase/'request.json']:
 result['sources_sha256'][str(pp.relative_to(ROOT))]=hashlib.sha256(pp.read_bytes()).hexdigest()

(HERE/'semantic-replication-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['counterexamples','composition','sources_sha256','matched_original_composition']}))
