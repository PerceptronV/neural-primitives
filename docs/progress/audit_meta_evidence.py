"""Independent saved-array audit of all 45 paired acquisition/recoding cells."""
import argparse
from collections import Counter, defaultdict
import math
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CAMPAIGNS=[
 'meta-structure-anchor-20261203-v2/acquisition',
 'meta-structure-anchor-parent-seed1-20261203-v1/acquisition',
 'meta-structure-bijection-20261203-v1',
 'meta-structure-bijection-parent1-20261203-v1',
]

def read(p): return json.loads(p.read_text())
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def entropy(counts):
 n=sum(counts);return -sum((v/n)*math.log2(v/n) for v in counts if v)

def language_statistics(base,condition,manifest,rows):
 codes=np.load(base/f'{condition}-codes.npy')
 goals=[i for i,r in enumerate(manifest['images']) if r['id'].startswith('test_ood/goal/')]
 assert len(goals)==512 and (codes[goals]>=0).all()
 joint=Counter((tuple(manifest['images'][i]['category']),tuple(codes[i])) for i in goals)
 cats=Counter(tuple(manifest['images'][i]['category']) for i in goals)
 messages=Counter(tuple(codes[i]) for i in goals)
 hz=entropy(messages.values());hc=entropy(cats.values());hjoint=entropy(joint.values())
 result={'message_entropy_bits':hz,'category_information_bits':hz+hc-hjoint,'within_category_entropy_bits':hjoint-hc,'category_entropy_bits':hc,'observed_messages':len(messages),'partitions':{}}
 for split,rr in rows.items():
  groups=defaultdict(Counter)
  for r in rr:groups[(tuple(r['candidates']),tuple(codes[r['goal']]))][r['target']]+=1
  floor=sum(sum(c.values())*entropy(c.values())*math.log(2) for c in groups.values())/len(rr)
  correct=sum(max(c.values()) for c in groups.values())
  result['partitions'][split]={'conditional_entropy_nats':floor,'oracle_accuracy':correct/len(rr),'unavoidable_errors':len(rr)-correct,'records':len(rr)}
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args()
 records=[];missing=[];source_hashes={};manifest_cache={};languages={}
 for name in CAMPAIGNS:
  base=ROOT/'runs'/name;cfg=read(base/'config.json');mp=Path(cfg['dataset'])/'manifest.json'
  if mp not in manifest_cache:manifest_cache[mp]=read(mp)
  manifest=manifest_cache[mp]
  rows={'old_id':manifest['splits']['val_id'],'old_ood':manifest['splits']['test_ood'],'bidirectional':read(base/'bidirectional.json')}
  targets={k:np.array([r['target'] for r in rr]) for k,rr in rows.items()}
  languages[name]={}
  for p in [base/'config.json',base/'bidirectional.json',mp]:source_hashes[str(p.relative_to(ROOT))]=digest(p)
  for condition in sorted(cfg['conditions']):
   languages[name][condition]=language_statistics(base,condition,manifest,rows)
   cp=base/f'{condition}-codes.npy';source_hashes[str(cp.relative_to(ROOT))]=digest(cp)
   for seed in cfg['consumer_seeds']:
    learner=base/'learners'/f'{condition}-{seed}';sp=learner/'summary.json'
    if not sp.exists():missing.append(str(learner.relative_to(ROOT)));continue
    summary=read(sp);curve={r['updates']:r for r in summary['curve']}
    assert sorted(curve)==sorted(cfg['checkpoints']),str(learner)
    assert max(curve)==cfg['updates']==16384 and cfg['batch_size']==16
    for step in cfg['checkpoints']:
     p=learner/f'predictions-{step}.npz';z=np.load(p)
     for split,target in targets.items():
      np.testing.assert_array_equal(z[f'{split}_target'],target)
      pred=z[f'{split}_predicted'];loss=z[f'{split}_nll'].astype(np.float64)
      assert pred.shape==loss.shape==target.shape and np.isfinite(loss).all() and loss.min()>=-1e-6
      correct=int((pred==target).sum());acc=correct/len(target);nll=float(loss.mean());saved=curve[step][split]
      assert correct==saved['correct'] and len(target)==saved['records']
      assert abs(acc-saved['accuracy'])<1e-12 and abs(nll-saved['nll'])<1e-7
      records.append(dict(campaign=name,condition=condition,consumer_seed=seed,updates=step,split=split,correct=correct,records=len(target),accuracy=acc,nll=nll))
     source_hashes[str(p.relative_to(ROOT))]=digest(p)
 # Invertible relabelling must leave every finite information/floor statistic unchanged.
 for renamed,original in [(CAMPAIGNS[2],CAMPAIGNS[0]),(CAMPAIGNS[3],CAMPAIGNS[1])]:
  for condition in ['original','meta_0']:
   a=languages[original][condition];b=languages[renamed][condition+'_scrambled']
   for key in ['message_entropy_bits','category_information_bits','within_category_entropy_bits']:
    assert abs(a[key]-b[key])<1e-12
   for part in a['partitions']:
    for key in ['conditional_entropy_nats','oracle_accuracy']:
     assert abs(a['partitions'][part][key]-b['partitions'][part][key])<1e-12
 summary={'complete':not missing,'expected_cells':45,'completed_cells':len(records)//27,'checked_partition_metrics':len(records),'missing_cells':missing,'checks':['All targets reconstructed from independent declared record manifests','All saved argmax counts and NLL means agree','Every terminal learner has all nine fixed checkpoints','All learner budgets are 16384 updates times batch16'],'source_sha256':source_hashes,'languages':languages,'records':records}
 if not args.partial and missing:raise RuntimeError(f'{len(missing)} cells incomplete; use --partial only for interim audit')
 assert summary['completed_cells']+len(missing)==45
 (HERE/'meta-evidence-audit.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps({k:v for k,v in summary.items() if k not in ['source_sha256','records','missing_cells','languages']}))
if __name__=='__main__':main()
