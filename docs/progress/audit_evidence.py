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
for arm in ['categorical','continuous']:
 base=Path('runs/nli-matched-continuous-20261203-v1')/arm/'assessment'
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
output={'passed':True,'results':results,'sources_sha256':files,'scope':'Independent saved-prediction reconstruction; does not rerun training or establish across-training-seed uncertainty.'}
(ROOT/'docs/progress/evidence-audit.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(results,indent=2))
