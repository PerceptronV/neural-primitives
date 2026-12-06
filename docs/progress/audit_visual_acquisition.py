"""Independent saved-prediction audit of all36 fresh visual interpreters."""
from collections import Counter, defaultdict
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sources={}
def read(p):
 p=Path(p);p=p if p.is_absolute() else ROOT/p
 sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return json.loads(p.read_text())
def arrays(p):
 sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return np.load(p)
base=ROOT/'runs/visual-nli-fresh-consumer-20261203-v1';cfg=read(base/'config.json');primary=Path(cfg['primary_run']);pcfg=read(primary/'config.json');old=read(Path(pcfg['dataset'])/'manifest.json');new=read(primary/'confirmation-bank/manifest.json')
parts={'old_id':old['splits']['val_id'],'old_ood':old['splits']['test_ood'],'bidirectional':read(primary/'bidirectional.json'),'confirmation':new['rows']}
records=[];curves=[];contexts=[];exceptions=[];pairing={};ceilings=[]
for mode in cfg['modes']:
 for gs in cfg['generator_seeds']:
  resident_root=Path(cfg['pooled_run']) if mode=='pooled' else primary
  for ds in cfg['consumer_seeds']:
   cell=base/'consumers'/f'{mode}-g{gs}-d{ds}';s=read(cell/'summary.json')
   assert s['updates']==8192 and s['examples_seen']==8192*128 and s['generator_unchanged'] and not s['preflight']
   pair=(s['initial_consumer_hash'],s['order_sha256']);assert pairing.setdefault(ds,pair)==pair
   source=Path(s['source_checkpoint']);assert hashlib.sha256(source.read_bytes()).hexdigest()==s['source_checkpoint_sha256'];sources[str(source.relative_to(ROOT))]=s['source_checkpoint_sha256']
   for part,rr in parts.items():
    target=np.array([r['target'] for r in rr]);images=new['images'] if part=='confirmation' else old['images']
    with arrays(cell/f'{part}.npz') as a:
     assert np.array_equal(target,a['target'])
     for cond in ['hard','soft','no_code','shuffle']:
      hit=a[cond+'_predicted']==target;nll=a[cond+'_nll'];q=s['final'][part][cond]
      assert np.isfinite(nll).all();assert int(hit.sum())==q['correct'];assert abs(hit.mean()-q['accuracy'])<1e-12;assert abs(nll.mean()-q['nll'])<1e-5
      records.append(dict(mode=mode,generator_seed=gs,consumer_seed=ds,partition=part,condition=cond,correct=int(hit.sum()),records=len(hit),accuracy=float(hit.mean()),nll=float(nll.mean())))
     groups=defaultdict(Counter)
     for row,code,t in zip(rr,a['hard_codes'],target):groups[(tuple(row['candidates']),tuple(code))][int(t)]+=1
     ceiling_count=sum(max(c.values()) for c in groups.values());hard_count=int((a['hard_predicted']==target).sum())
     ceilings.append(dict(mode=mode,generator_seed=gs,consumer_seed=ds,partition=part,ceiling_count=ceiling_count,records=len(target),observed_count=hard_count))
     if hard_count>ceiling_count:
      assert mode=='pooled' and gs==2 and ds in (1,2) and part=='old_id' and hard_count-ceiling_count==ds
      exceptions.append(dict(mode=mode,generator_seed=gs,consumer_seed=ds,partition=part,excess_correct=hard_count-ceiling_count))
     if part in ['bidirectional','confirmation']:
      goalood=np.array([all(v>=2 for v in images[r['goal']]['category']) for r in rr]);boardood=np.array([any(all(v>=2 for v in images[i]['category']) for i in r['candidates']) for r in rr]);masks={'id_target_id_board':~boardood,'id_target_ood_board':~goalood&boardood,'ood_target':goalood};assert np.all(sum(masks.values())==1)
      with arrays(resident_root/'models'/f'{mode}-seed{gs}'/f'{part}.npz') as b:
       assert np.array_equal(target,b['target'])
       for group,mask in masks.items():
        contexts.append(dict(mode=mode,generator_seed=gs,consumer_seed=ds,partition=part,group=group,records=int(mask.sum()),fresh_accuracy=float((a['hard_predicted'][mask]==target[mask]).mean()),resident_accuracy=float((b['hard_predicted'][mask]==target[mask]).mean())))
   validation=read(cell/'validation.json');assert [r['updates'] for r in validation]==cfg['validation_updates'];target=np.array([r['target'] for r in parts['old_id']])
   for row in validation:
    with arrays(cell/f"validation-{row['updates']}.npz") as a:
     assert np.array_equal(target,a['target'])
     for cond in ['hard','soft']:
      hit=a[cond+'_predicted']==target;assert int(hit.sum())==row[cond]['correct'];assert abs(a[cond+'_nll'].mean()-row[cond]['nll'])<1e-5
      curves.append(dict(mode=mode,generator_seed=gs,consumer_seed=ds,updates=row['updates'],condition=cond,accuracy=float(hit.mean()),nll=float(a[cond+'_nll'].mean())))
assert len(exceptions)==2;tie=read(base/'numerical-tie-audit.json');assert all(r['cpu_float32_accuracy']==1/7 and r['cpu_float64_head_accuracy']==1/7 for r in tie['rows'])
(HERE/'visual-acquisition-audit.json').write_text(json.dumps(dict(passed=True,cells=36,records=records,curves=curves,contexts=contexts,ceilings=ceilings,numerical_exceptions=exceptions,sources_sha256=sources,scope='Independent saved-array/manifest audit; all outcomes retained. Two chance-level pooled cells exceed the ideal exact-input ceiling by1/2 rows due to recorded near-tie numerical variation; not corrected or filtered.'),indent=2)+'\n')
print(f'Verified36cells, {len(records)} endpoint metrics and {len(curves)} learning-curve metrics; retained2numerical exceptions')
