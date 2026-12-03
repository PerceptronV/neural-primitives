"""Independent saved-array and full-checkpoint audit of seven-minute NLI probes."""
import itertools,json,shutil
from pathlib import Path
import numpy as np,torch
from primitive_semantics_replication import FullExecutor
from primitive_semantics_nli import ROOT
from language_regularisation.common.provenance import write_json,module_hash
from experiments.nli_paper_control.data import checksum

out=ROOT/'runs/primitive-semantics-seven-minute-audit-20261203-v1';out.mkdir(exist_ok=False)
partial=ROOT/'runs/seven-minute-partial-tag-20261203-v1';context=ROOT/'runs/seven-minute-token80-20261203-v1'
p=np.load(partial/'predictions.npz');c=np.load(context/'arrays.npz');pm=json.loads((partial/'metrics.json').read_text());cm=json.loads((context/'metrics.json').read_text())
rng=np.random.default_rng(2026120372);x=rng.integers(100,size=(1024,20));rank=rng.random(x.shape).argsort(axis=1).argsort(axis=1);np.testing.assert_array_equal(x,p['x']);np.testing.assert_array_equal(rank,p['rank'])
rng=np.random.default_rng(2026120371);cal=rng.integers(100,size=(4096,20));test=rng.integers(100,size=(2048,20));donor=rng.integers(100,size=test.shape);positions=np.arange(len(test))%20;donor[np.arange(len(test)),positions]=test[np.arange(len(test)),positions]
for key,a in [('calibration',cal),('test',test),('donor',donor),('positions',positions)]:np.testing.assert_array_equal(a,c[key])
add,rotate=(x+5)%100,np.roll(x,-2,axis=1);mask=add!=rotate;rows=[];list_rows=[]
for n in [0,1,5,10,15,19,20]:
 tag=rank<n;y=p[str(n)]
 for tagged in [False,True]:
  m=mask&(tag==tagged)
  if m.any():rows.append(dict(tagged_count=n,at_tagged_position=tagged,n=int(m.sum()),rotate=int(((y==rotate)&m).sum()),add=int(((y==add)&m).sum())))
 list_rows.append({'tagged_count':n,'all_add_lists':int(np.all(y==add,-1).sum()),'all_rotate_lists':int(np.all(y==rotate,-1).sum()),'other_or_mixed_lists':int((~np.all(y==add,-1)&~np.all(y==rotate,-1)).sum())})
assert rows==pm
context_rescore={}
for name in ['bare','tagged']:
 fit,truth,other=[c[f'{name}_{k}'] for k in ['fit','truth','other']];counts=np.zeros((20,100,101),dtype=np.int64);np.add.at(counts,(np.broadcast_to(np.arange(20),cal.shape),cal,fit+1),1);assert counts.sum(-1).min()>0
 lookups={'increment':(test+1)%100,'value':counts.sum(0).argmax(-1)[test]-1,'position_value':counts.argmax(-1)[np.arange(20),test]-1};r={k:{'exact_lists':int(np.all(v==truth,-1).sum()),'correct_positions':int((v==truth).sum())} for k,v in lookups.items()};changed=np.flatnonzero(truth[np.arange(len(test)),positions]!=other[np.arange(len(test)),positions]);r['changed_context_count']=len(changed)
 if len(changed):
  i=int(changed[0]);j=int(positions[i]);r['first_witness']={'row':i,'position':j,'input':int(test[i,j]),'original':int(truth[i,j]),'replaced':int(other[i,j])}
 assert r==cm[name];context_rescore[name]=r
# Counterfactuals are fixed to the first saved witness before evaluating them.
i=cm['tagged']['first_witness']['row'];j=cm['tagged']['first_witness']['position'];base=test[i];replacement=donor[i];different=[k for k in range(20) if k!=j and base[k]!=replacement[k]]
plan={'witness_row':i,'fixed_position':j,'fixed_value':int(base[j]),'original':base.tolist(),'donor':replacement.tolist(),'differing_positions':different,'tests':'For every changed context position: transplant its donor value into original, and restore its original value in donor. Then exhaustively transplant every pair of differing context positions. No focal-position edit.'}
write_json(out/'request.json',{'partial_source_sha256':checksum(ROOT/'scripts/talk_nli_partial_tag.py'),'context_source_sha256':checksum(ROOT/'scripts/talk_nli_context_probe.py'),'partial_arrays_sha256':checksum(partial/'predictions.npz'),'context_arrays_sha256':checksum(context/'arrays.npz'),'counterfactual_plan':plan,'source_sha256':checksum(__file__)})
torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
ckpt=ROOT/'runs/nli-4x512-gen01-int05-20261117-v1/training/best-id-diagnostic.pt';ex=FullExecutor(ckpt,'cuda:0');eps=json.loads((ROOT/'runs/primitive-semantics-flag-20261203-v1/summary.json').read_text())['calibrated_epsilon']
def predict(a,token,mass):
 predictions=[];distributions=[]
 for start in range(0,len(a),128):
  part=a[start:start+128];state=ex.state(part);m=torch.as_tensor(mass[start:start+128] if np.ndim(mass)>0 else np.full(part.shape,mass),device=ex.device,dtype=state.dtype);state=state*(1-m[...,None]);state[:,:,4]+=m;assert torch.equal(state.argmax(-1),ex.state(part).argmax(-1));q=ex.step(state,token);predictions.append(q.argmax(-1).cpu().numpy()-1);distributions.append(q[:,j].cpu().numpy())
 return np.concatenate(predictions),np.concatenate(distributions)
replay=[]
for n in [0,1,5,10,15,19,20]:
 actual,_=predict(x,56,(rank<n)*eps);replay.append({'probe':'partial_tag','condition':n,'differing_positions':int((actual!=p[str(n)]).sum())})
for name,mass in [('bare',0.),('tagged',eps)]:
 for field,a in [('fit',cal),('truth',test),('other',donor)]:
  actual,_=predict(a,80,mass);replay.append({'probe':'context','condition':name+'_'+field,'differing_positions':int((actual!=c[f'{name}_{field}']).sum())})
inputs=[base,replacement];specs=[{'kind':'original','changed':[]},{'kind':'donor','changed':different}]
for k in different:
 a=base.copy();a[k]=replacement[k];inputs.append(a);specs.append({'kind':'single_transplant','changed':[k]})
 a=replacement.copy();a[k]=base[k];inputs.append(a);specs.append({'kind':'single_restore','changed':[k]})
for pair in itertools.combinations(different,2):
 a=base.copy();a[list(pair)]=replacement[list(pair)];inputs.append(a);specs.append({'kind':'pair_transplant','changed':list(pair)})
inputs=np.array(inputs);prediction,q=predict(inputs,80,eps);bare,bareq=predict(inputs,80,0.)
for k,row in enumerate(specs):row.update(output=int(prediction[k,j]),bare_output=int(bare[k,j]),probability36=float(q[k,37]),probability57=float(q[k,58]))
np.savez_compressed(out/'counterfactuals.npz',inputs=inputs,predictions=prediction,bare_predictions=bare,focal_probabilities=q,bare_focal_probabilities=bareq)
write_json(out/'summary.json',{'saved_metrics_exact':True,'source_seeds_reproduce_inputs':True,'excluded_equal_operation_positions':int((~mask).sum()),'partial_list_counts':list_rows,'context_metrics':context_rescore,'official_full_checkpoint_sha256':checksum(ckpt),'full_checkpoint_replays':replay,'counterfactuals':specs,'weights_unchanged':module_hash(ex.d)==ex.hash and module_hash(ex.g)==ex.ghash})
shutil.copy(__file__,out/'executed_source.py');print(json.dumps({'replay_mismatches':replay,'single_changes':[r for r in specs if r['kind'] in ['single_transplant','single_restore']],'pairs_with_output57':[r for r in specs if r['kind']=='pair_transplant' and r['output']==57]}))
