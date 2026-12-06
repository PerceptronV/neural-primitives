"""Independent NumPy reconstruction of all18 resident and noisy-channel outcomes."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sources={};results=[]
def read(p):
 p=ROOT/p;sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
for rel,expected in [('runs/visual-nli-predicates-20261203-v2',9),('runs/visual-nli-pooled-20261203-v1',3),('runs/visual-nli-hard-forward-20261203-v1',6)]:
 base=Path(rel);cfg=read(base/'config.json');manifest=read(Path(cfg['dataset'])/'manifest.json');new=read(base/'confirmation-bank/manifest.json');pairs=read(base/'bidirectional.json');folders=sorted((ROOT/base/'models').glob('*/summary.json'));assert len(folders)==expected
 rows={'old_id':manifest['splits']['val_id'],'old_ood':manifest['splits']['test_ood'],'bidirectional':pairs,'confirmation':new['rows']}
 for f in folders:
  s=read(f.relative_to(ROOT));assert s['updates']==24000 and s['test_id_evaluated'] is False
  out={'run':rel,'model':f.parent.name,'counts':{}}
  for part,rr in rows.items():
   p=f.parent/f'{part}.npz';sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();q=read((f.parent/f'{part}.json').relative_to(ROOT))
   with np.load(p) as a:
    target=np.array([r['target'] for r in rr]);assert np.array_equal(target,a['target'])
    for condition in ['hard','soft','no_code','shuffle']:
     correct=int((a[f'{condition}_predicted']==target).sum());assert correct==q[condition]['correct'];assert abs(correct/len(target)-q[condition]['accuracy'])<1e-12
     assert abs(float(a[f'{condition}_nll'].mean())-q[condition]['nll'])<1e-5
     out['counts'][f'{part}/{condition}']=[correct,len(target)]
  results.append(out)
base=Path('runs/visual-nli-noisy-validation-20261203-v1');req=read(base/'request.json');summary=read(base/'summary.json');assert summary['passed'];new=read(Path('runs/visual-nli-predicates-20261203-v2/confirmation-bank/manifest.json'));target=np.array([new['rows'][i]['target'] for i in req['indices']]).reshape(512,2);noise=[]
for p in sorted((ROOT/base).glob('*-seed[0-9].npz')):
 sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();channel,rest=p.stem.split('-',1);mode,seed=rest.rsplit('-seed',1);seed=int(seed)
 with np.load(p) as a:
  assert np.array_equal(a['target'],target);hit=a['predicted']==target[None,None]
  for ci,cond in enumerate(req['conditions']):
   r=next(r for r in summary['rows'] if r['mode']==mode and r['seed']==seed and r['training_channel']==channel and r['condition']==cond)
   assert abs(float(hit[ci].mean())-r['accuracy'])<1e-12
   assert abs(float(a['nll'][ci].mean())-r['nll'])<1e-5
   if ci<2:assert np.array_equal(a['predicted'][ci],np.broadcast_to(a['predicted'][ci,0],a['predicted'][ci].shape))
   noise.append({'model':p.stem,'condition':cond,'correct_repeated_draws':int(hit[ci].sum()),'evaluations':int(hit[ci].size)})
assert len(noise)==72
(HERE/'visual-evidence-audit.json').write_text(json.dumps({'passed':True,'resident_models':len(results),'resident_counts':results,'noise_conditions':noise,'sources_sha256':sources,'scope':'Independent saved-prediction/count replay, not rerun training; sealed-image ancillary exposure is disclosed separately.'},indent=2)+'\n')
print(f'Verified {len(results)} models ×4partitions ×4conditions, plus72noisy-forward conditions')
