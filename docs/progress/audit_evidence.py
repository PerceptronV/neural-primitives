"""Independent saved-prediction checks for claims included in the presentation."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
files={}
def read(path):
 p=ROOT/path;files[str(path)]=hashlib.sha256(p.read_bytes()).hexdigest()
 return json.loads(p.read_text())
results={}
for arm,base in [(a,Path('runs/nli-matched-continuous-20261203-v1')/a/'assessment') for a in ['categorical','continuous']] + [('nli_independent_seed1',Path('runs/primitive-semantics-seed1-20261203-v1/assessment'))]:
 s=read(base/'summary.json');v=read(base/'verification.json');out={}
 for part in ['val_id','test_id','test_ood']:
  with np.load(ROOT/base/f'{part}-evidence.npz') as e:target=e['y'][:,-3:]+1  # predictions retain categorical index0=padding; raw evidence is0..99
  for cond,q in s['scores'][part].items():
   name=f'{part}-{cond}.npz';p=ROOT/base/name
   assert hashlib.sha256(p.read_bytes()).hexdigest()==v['files'][name]
   with np.load(p) as a:
    correct=(a['predictions']==target).all(-1)
    assert np.array_equal(correct,a['correct'])
    assert int(correct.sum())==q['correct']
    assert abs(correct.mean()-q['exact_accuracy'])<1e-12
   out[f'{part}/{cond}']={'correct':int(correct.sum()),'queries':int(correct.size)}
 results[arm]=out
# Original selected63k model: independently recheck the compaction-preserved predictions.
base=Path('runs/nli-vocabulary-diagnostic-20261201-v1');v=read(base/'compact-verification.json');original={}
for part in ['val_id','test_id','test_ood']:
 p=ROOT/base/f'compact-{part}.npz';files[str(base/f'compact-{part}.npz')]=hashlib.sha256(p.read_bytes()).hexdigest()
 with np.load(p) as z:
  y=np.load(ROOT/'runs/nli-paper-control-20261103-v1/dataset'/f'{part}.y.npy',mmap_mode='r')[z['ordered_episode_indices'],-3:]+1
  hit=(z['original_predictions']==y).all(-1)
  assert np.array_equal(hit,z['original_correct']) and np.array_equal(z['original_predictions'],z['compact_predictions'])
  assert int(hit.sum())==v['partitions'][part]['original_correct']
  original[part]={'correct':int(hit.sum()),'queries':int(hit.size)}
results['nli_original_selected63k']=original

base=Path('runs/primitive-semantics-flag-20261203-v1')
s=read(base/'summary.json');p=ROOT/base/'arrays.npz';files[str(base/'arrays.npz')]=hashlib.sha256(p.read_bytes()).hexdigest()
with np.load(p) as a:
 assert np.array_equal(a['prefix'].argmax(-1)-1,a['input'])
 assert np.isclose(a['prefix'].sum(-1),1,atol=1e-6).all()
 for r in s['records']:
  pred=a[f"{r['token']}_{r['condition']}"];target=a[f"{r['token']}_target"]
  assert abs((pred==target).all(-1).mean()-r['accuracy'])<1e-12
  assert abs((pred==a[f"{r['token']}_hard"]).all(-1).mean()-r['arithmetic_agreement'])<1e-12
 results['flag']={'records_verified':len(s['records']),'inputs_per_record':len(a['input']),'modal_prefix_identity':True,'tag_integer_value':s['tag_value'],'calibrated_epsilon':s['calibrated_epsilon']}
# Independently rescore every tail intervention from saved raw predictions.
base=Path('runs/primitive-semantics-trace53-20261203-v1');s=read(base/'summary.json');p=ROOT/base/'arrays.npz';files[str(base/'arrays.npz')]=hashlib.sha256(p.read_bytes()).hexdigest()
with np.load(p) as a:
 for dist in ['iid','exclude53']:
  x=a[f'{dist}_input'];target=np.roll(x,-1,axis=-1);donor=target[a[f'{dist}_donors']];state=a[f'{dist}_states'][3]
  assert (state.argmax(-1)==54).all()
  for r in s['rows']:
   if r['distribution']!=dist:continue
   pred=a[f"{dist}_{r['condition']}"]
   assert int((pred==target).all(-1).sum())==r['recipient_correct']
   assert int((pred==donor).all(-1).sum())==r['donor_correct']
 results['tail_data']={'records_verified':len(s['rows']),'inputs_per_distribution':1024,'all_modal_values_are_53':True}
# Verify family-solver outputs and support fits without importing its implementation.
base=Path('runs/primitive-semantics-family-control-20261203-v1');rr=read(base/'records.json');s=read(base/'summary.json');data=ROOT/'runs/nli-paper-control-20261103-v1/dataset';arrays={part:{k:np.load(data/f'{part}.{k}.npy',mmap_mode='r') for k in ['x','y']} for part in ['test_id','test_ood']}
arrays['independent']=dict(np.load(ROOT/'runs/primitive-semantics-search-20261203-v1/independent-data.npz'))
counts={}
for r in rr:
 x=arrays[r['partition']]['x'][r['index']];y=arrays[r['partition']]['y'][r['index']];perm=np.array(r['fit']['permutation']);offset=r['fit']['offset'];assert np.array_equal(np.sort(perm),np.arange(20));assert 0<=offset<100
 predicted=(x[:,perm]+offset)%100
 assert np.array_equal(predicted[:3],y[:3])
 assert np.array_equal(predicted[3:],r['prediction'])
 correct=int((predicted[3:]==y[3:]).all(-1).sum());assert correct==r['correct'];counts[r['partition']]=counts.get(r['partition'],0)+correct
for r in s['rows']:assert counts[r['partition']]==r['correct']
results['known_family_solver']={'correct_by_partition':counts,'support_and_query_replay':True,'episodes':len(rr)}
output={'passed':True,'results':results,'sources_sha256':files,'scope':'Independent saved-prediction reconstruction; does not rerun training or establish across-training-seed uncertainty.'}
(ROOT/'docs/progress/evidence-audit.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(results,indent=2))
